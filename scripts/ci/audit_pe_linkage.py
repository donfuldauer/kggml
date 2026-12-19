#!/usr/bin/env python3
"""Audits a Windows (PE) engine build: dynamic linkage against the :kggml-runtime ggml, no ggml copy (issue #155).

The ELF / Mach-O audits (audit-{whisper,llama,diffusion,upscaler,transcribe}-linkage.sh) use readelf / nm / otool. A
cross-compiled Windows build (windows-arm64 on an x64 runner) cannot be loaded there, so this reads the PE import and
export tables directly (no dumpbin / llvm-readobj needed, so it also runs on Linux and macOS):

  * kggml_<engine>.dll and kggml_<engine>_jni.dll exist and are PE images for the expected architecture;
  * kggml_<engine>.dll imports ggml.dll, ggml-base.dll and kggml_runtime.dll, and imports ggml_* / gguf_* functions
    from the runtime's ggml DLLs (it uses the shared runtime, not a private copy);
  * kggml_<engine>.dll exports no ggml_* / gguf_* name (in particular none that the runtime's ggml DLLs export),
    no other engine's upstream API, and no test hooks; it exports the upstream + kggml C ABI the bindings need;
  * kggml_<engine>_jni.dll imports kggml_<engine>.dll and exports only JNI entry points (Java_* / JNI_On*).

llama_mtmd audits kggml-llama-multimodal's add-on library (issue #450) the same way, except that kggml_llama_mtmd.dll
imports kggml_llama.dll and ggml-base.dll (not kggml_runtime.dll) and exports libmtmd but no llama_* name. llama_agent
audits kggml-llama-agent's library (issue #407) like llama_mtmd: it exports only its kggml_llama_agent_* C ABI (its
private copy of llama.cpp's chat layer and Jinja engine stays hidden).

transcribe_fastconformer audits kggml-transcribe-fastconformer's add-on library (issue #403) like llama_mtmd: it imports
kggml_transcribe.dll (transcribe.cpp's shared scaffolding) and ggml-base.dll, and exports only its C ABI.

Usage: audit_pe_linkage.py <whisper|llama|llama_mtmd|llama_agent|diffusion|upscaler|transcribe|transcribe_fastconformer>
                           <engine-bin-dir> <runtime-bin-dir> [--arch x86_64|aarch64]
       audit_pe_linkage.py gpu-addon <module.dll> <api-loader.dll> [--arch x86_64|aarch64]
       audit_pe_linkage.py hardening <dll-or-dir> [...] [--arch x86_64|aarch64]

gpu-addon audits a desktop GPU backend add-on module (kggml-runtime-vulkan's ggml-vulkan.dll, issue #92): a PE image
for the expected architecture that exports ggml_backend_init (GGML_BACKEND_DL), imports ggml_* functions from
ggml-base.dll (the runtime's, already loaded in the process) and the API loader (vulkan-1.dll), imports no ggml.dll /
ggml-cpu*.dll, and exports no ggml core / CPU backend / registry symbol (no second ggml inside the module).

hardening (issue #204; also part of the two audits above) checks every given DLL (or every *.dll in a given
directory): ASLR with high-entropy addresses (DYNAMIC_BASE, HIGH_ENTROPY_VA) and DEP (NX_COMPAT) everywhere, and on
x86_64, which MSVC builds with kggml-common.cmake's KGGML_HARDENING flags, Control Flow Guard (/guard:cf: GUARD_CF)
and CET shadow-stack compatibility (/CETCOMPAT: the extended DLL characteristics debug entry). The windows-arm64
preset links with lld-link, whose defaults give the first three.
"""

import glob
import os
import struct
import sys

PE_MACHINES = {0x8664: "x86_64", 0xAA64: "aarch64"}

REQUIRED_EXPORTS = {
    "whisper": [
        "whisper_full_with_state",
        "whisper_init_from_file_with_params_no_state",
        "kggml_whisper_transcribe",
        "kggml_whisper_request_abort",
        "kggml_whisper_pcm_to_whisper",
    ],
    "llama": [
        "llama_decode",
        "llama_model_load_from_file",
        "llama_set_abort_callback",
        "llama_sampler_init_grammar",
        "llama_state_seq_get_data",
        "kggml_llama_model_load",
        "kggml_llama_decode",
        "kggml_llama_request_abort",
        "kggml_llama_state_save",
        "kggml_llama_sampler_create",
        "kggml_llama_get_embeddings",
        "kggml_llama_addon_interface",
    ],
    # kggml-llama-multimodal's library (issue #450): libmtmd + its C ABI, on top of kggml_llama.dll.
    "llama_mtmd": [
        "mtmd_init_from_file",
        "mtmd_tokenize",
        "mtmd_helper_bitmap_init_from_buf",
        "kggml_llama_mtmd_version",
        "kggml_llama_mtmd_check_engine",
        "kggml_llama_mtmd_tokenize",
        "kggml_llama_mtmd_eval_chunks",
        "kggml_llama_mtmd_chunks_free",
    ],
    # kggml-llama-agent's library (issue #407): llama.cpp's chat layer behind its C ABI, on top of kggml_llama.dll.
    "llama_agent": [
        "kggml_llama_agent_version",
        "kggml_llama_agent_check_engine",
        "kggml_llama_agent_last_error",
        "kggml_llama_agent_templates_init",
        "kggml_llama_agent_session_init",
        "kggml_llama_agent_session_feed",
        "kggml_llama_agent_session_message",
    ],
    "diffusion": [
        "new_sd_ctx",
        "free_sd_ctx",
        "generate_image",
        "sd_set_progress_callback",
        "sd_get_system_info",
        "kggml_diffusion_context_create",
        "kggml_diffusion_context_free",
        "kggml_diffusion_generate",
        "kggml_diffusion_image_free",
        "kggml_diffusion_request_abort",
        "kggml_diffusion_clear_abort",
        "kggml_diffusion_last_error",
        "kggml_diffusion_upstream_commit",
    ],
    # #292: the ESRGAN upscaler exports its C ABI only (stable-diffusion.cpp's SD_API is empty without SD_BUILD_DLL).
    "upscaler": [
        "kggml_upscaler_create",
        "kggml_upscaler_free",
        "kggml_upscaler_upscale",
        "kggml_upscaler_image_free",
        "kggml_upscaler_request_abort",
        "kggml_upscaler_clear_abort",
        "kggml_upscaler_last_error",
        "kggml_upscaler_upstream_commit",
    ],
    # #402: transcribe.cpp builds inside kggml_transcribe.dll. #403: the DLL exports all its symbols (CMake's
    # WINDOWS_EXPORT_ALL_SYMBOLS) for the model-family add-ons, so transcribe.cpp's own C API is exported too: harmless
    # on Windows, where an import names its DLL (no interposition between libraries).
    "transcribe": [
        "kggml_transcribe_init_from_file",
        "kggml_transcribe_free",
        "kggml_transcribe_run",
        "kggml_transcribe_stream_feed",
        "kggml_transcribe_request_abort",
        "kggml_transcribe_clear_abort",
        "kggml_transcribe_last_error",
        "kggml_transcribe_upstream_commit",
    ],
    # #403: kggml-transcribe-fastconformer's add-on (transcribe.cpp's parakeet family): its C ABI only, transcribe.cpp's
    # scaffolding and ggml imported from kggml_transcribe.dll and the runtime.
    "transcribe_fastconformer": [
        "kggml_transcribe_fastconformer_install",
        "kggml_transcribe_fastconformer_version",
        "kggml_transcribe_fastconformer_family",
    ],
}

# Upstream API prefixes of the *other* engines: finding one exported means an engine embeds another's library.
FOREIGN_PREFIXES = {
    "whisper": ("llama_", "mtmd_", "new_sd_ctx", "generate_image", "sd_"),
    "llama": ("whisper_", "mtmd_", "kggml_llama_mtmd_", "kggml_llama_agent_", "new_sd_ctx", "generate_image", "sd_"),
    # The add-on uses llama.cpp from kggml_llama.dll: exporting llama_* would mean a second llama.cpp copy.
    "llama_mtmd": ("whisper_", "llama_", "kggml_llama_model", "new_sd_ctx", "generate_image", "sd_"),
    # Only its C ABI: no llama.cpp, libmtmd, or chat-layer (common_*) export.
    "llama_agent": (
        "whisper_",
        "llama_",
        "mtmd_",
        "kggml_llama_model",
        "common_",
        "new_sd_ctx",
        "generate_image",
        "sd_",
    ),
    "diffusion": ("whisper_", "llama_", "mtmd_"),
    "upscaler": ("whisper_", "llama_", "mtmd_", "new_sd_ctx", "generate_image", "sd_", "new_upscaler_ctx", "upscale"),
    "transcribe": (
        "whisper_",
        "llama_",
        "mtmd_",
        "new_sd_ctx",
        "generate_image",
        "sd_",
        "kggml_transcribe_fastconformer_",
    ),
    # Only its C ABI: the scaffolding and the transcribe.cpp C API belong to kggml_transcribe.dll.
    "transcribe_fastconformer": (
        "whisper_",
        "llama_",
        "mtmd_",
        "new_sd_ctx",
        "generate_image",
        "sd_",
        "transcribe_",
        "kggml_transcribe_init",
        "kggml_transcribe_run",
        "?",
    ),
}

JNI_ENTRY = {
    "whisper": "Java_com_donfuldauer_kggml_whisper_KggmlWhisperJni_nativeTranscribe",
    "llama": "Java_com_donfuldauer_kggml_llama_KggmlLlamaJni_nativeDecode",
    "llama_mtmd": "Java_com_donfuldauer_kggml_llama_multimodal_KggmlLlamaMtmdJni_nativeMtmdEvalChunks",
    "llama_agent": "Java_com_donfuldauer_kggml_llama_agent_KggmlLlamaAgentJni_nativeSessionFeed",
    "diffusion": "Java_com_donfuldauer_kggml_diffusion_KggmlDiffusionJni_nativeGenerate",
    "upscaler": "Java_com_donfuldauer_kggml_upscaler_KggmlUpscalerJni_nativeUpscale",
    "transcribe": "Java_com_donfuldauer_kggml_transcribe_KggmlTranscribeJni_nativeStreamFeed",
    "transcribe_fastconformer": (
        "Java_com_donfuldauer_kggml_transcribe_fastconformer_KggmlTranscribeFastConformerJni_nativeInstall"
    ),
}

RUNTIME_DLLS = ("ggml.dll", "ggml-base.dll", "kggml_runtime.dll")

# The DLLs an engine's library must import. An add-on library imports its engine's DLL (whose llama.cpp it uses)
# and ggml from the runtime; it needs nothing of kggml_runtime.dll itself.
REQUIRED_IMPORTS = {
    "llama_mtmd": ("ggml-base.dll", "kggml_llama.dll"),
    "llama_agent": ("ggml-base.dll", "kggml_llama.dll"),
    "transcribe_fastconformer": ("ggml-base.dll", "kggml_transcribe.dll"),
}


class PeError(Exception):
    """A file that is not a PE image, or a malformed / truncated one."""


class PeImage:
    """The machine, imports ({dll lower-case: [function names]}) and export names of a PE image."""

    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = f.read()
        d = self.data
        if len(d) < 0x40 or d[:2] != b"MZ":
            raise PeError(f"{path}: not a PE image (no MZ header)")
        pe = self._u32(0x3C)
        if d[pe : pe + 4] != b"PE\0\0":
            raise PeError(f"{path}: not a PE image (no PE signature)")
        machine, n_sections = struct.unpack_from("<HH", d, pe + 4)
        opt_size = struct.unpack_from("<H", d, pe + 20)[0]
        opt = pe + 24
        magic = struct.unpack_from("<H", d, opt)[0]
        if magic == 0x20B:
            self.pe32plus, n_dirs_off, dirs_off = True, opt + 108, opt + 112
        elif magic == 0x10B:
            self.pe32plus, n_dirs_off, dirs_off = False, opt + 92, opt + 96
        else:
            raise PeError(f"{path}: unknown optional header magic 0x{magic:x}")
        n_dirs = self._u32(n_dirs_off)
        self.dirs = [struct.unpack_from("<II", d, dirs_off + 8 * i) for i in range(min(n_dirs, 16))]
        self.sections = []
        sec = opt + opt_size
        for i in range(n_sections):
            vsize, va, raw_size, raw_ptr = struct.unpack_from("<IIII", d, sec + 40 * i + 8)
            self.sections.append((va, max(vsize, raw_size), raw_ptr, raw_size))
        self.path = path
        self.arch = PE_MACHINES.get(machine, f"machine=0x{machine:04x}")
        self.dll_characteristics = struct.unpack_from("<H", d, opt + 70)[0]
        self.exports = self._read_exports()
        self.imports = self._read_imports()
        self.ex_dll_characteristics = self._read_ex_dll_characteristics()

    def _u32(self, off):
        if off + 4 > len(self.data):
            raise PeError(f"truncated PE image (offset 0x{off:x})")
        return struct.unpack_from("<I", self.data, off)[0]

    def _off(self, rva):
        for va, size, raw_ptr, raw_size in self.sections:
            if va <= rva < va + size:
                if rva - va >= raw_size:
                    raise PeError(f"RVA 0x{rva:x} lies in uninitialised data")
                return raw_ptr + (rva - va)
        raise PeError(f"RVA 0x{rva:x} is outside every section")

    def _cstr(self, rva):
        off = self._off(rva)
        end = self.data.find(b"\0", off)
        if end < 0:
            raise PeError(f"unterminated string at RVA 0x{rva:x}")
        return self.data[off:end].decode("ascii", "replace")

    def _dir(self, index):
        return self.dirs[index] if index < len(self.dirs) else (0, 0)

    def _read_exports(self):
        rva, size = self._dir(0)
        if not rva or not size:
            return set()
        off = self._off(rva)
        n_names = self._u32(off + 24)
        names_off = self._off(self._u32(off + 32)) if n_names else 0
        return {self._cstr(self._u32(names_off + 4 * i)) for i in range(n_names)}

    def _read_imports(self):
        imports: dict[str, list[str]] = {}
        rva, size = self._dir(1)
        if not rva or not size:
            return imports
        off = self._off(rva)
        thunk_size = 8 if self.pe32plus else 4
        ordinal_flag = 1 << (63 if self.pe32plus else 31)
        while True:
            oft, _, _, name_rva, ft = struct.unpack_from("<IIIII", self.data, off)
            if not (oft or name_rva or ft):
                break
            funcs = []
            thunk = self._off(oft or ft)
            while True:
                fmt = "<Q" if self.pe32plus else "<I"
                value = struct.unpack_from(fmt, self.data, thunk)[0]
                if not value:
                    break
                if value & ordinal_flag:
                    funcs.append(f"#{value & 0xFFFF}")
                else:
                    funcs.append(self._cstr((value & 0x7FFFFFFF) + 2))  # skip the 2-byte hint
                thunk += thunk_size
            imports.setdefault(self._cstr(name_rva).lower(), []).extend(funcs)
            off += 20
        return imports

    def _read_ex_dll_characteristics(self):
        """IMAGE_DLLCHARACTERISTICS_EX_* from the debug directory (type 20), or 0 when absent."""
        rva, size = self._dir(6)
        if not rva or not size:
            return 0
        off = self._off(rva)
        for i in range(size // 28):
            entry = off + 28 * i
            kind, data_size = struct.unpack_from("<II", self.data, entry + 12)
            raw = self._u32(entry + 24)
            if kind == DEBUG_TYPE_EX_DLLCHARACTERISTICS and data_size >= 4:
                return self._u32(raw)
        return 0


DEBUG_TYPE_EX_DLLCHARACTERISTICS = 20
HARDENING_FLAGS = {"DYNAMIC_BASE": 0x0040, "HIGH_ENTROPY_VA": 0x0020, "NX_COMPAT": 0x0100}
GUARD_CF = 0x4000
EX_CET_COMPAT = 0x0001


def hardening_errors(img, arch):
    """Missing hardening flags of one PE image (see the module docstring)."""
    name = os.path.basename(img.path)
    missing = [flag for flag, bit in HARDENING_FLAGS.items() if not img.dll_characteristics & bit]
    if arch == "x86_64":
        if not img.dll_characteristics & GUARD_CF:
            missing.append("GUARD_CF (/guard:cf)")
        if not img.ex_dll_characteristics & EX_CET_COMPAT:
            missing.append("CET_COMPAT (/CETCOMPAT)")
    return [f"{name} is not hardened: missing {', '.join(missing)}"] if missing else []


def audit_hardening(paths, arch):
    dlls = []
    for path in paths:
        if os.path.isdir(path):
            dlls += sorted(glob.glob(os.path.join(path, "*.dll")))
        else:
            dlls.append(path)
    if not dlls:
        return [f"no DLLs found in {', '.join(paths)}"]
    errors = []
    for path in dlls:
        img = PeImage(path)
        if img.arch != arch:
            errors.append(f"{os.path.basename(path)} is built for {img.arch}, expected {arch}")
        errors += hardening_errors(img, arch)
    if not errors:
        print(f"ok   hardening ({arch}): {len(dlls)} DLL(s)")
    return errors


def is_ggml_name(name):
    return name.startswith(("ggml_", "gguf_"))


def audit(engine, engine_dir, runtime_dir, arch):
    errors = []
    ggml_dlls = sorted(p for p in glob.glob(os.path.join(runtime_dir, "ggml*.dll")))
    if not ggml_dlls:
        return [f"{runtime_dir}: no ggml*.dll (build the {arch} runtime first)"]
    ggml_exports = set()
    for path in ggml_dlls:
        img = PeImage(path)
        if img.arch != arch:
            errors.append(f"{os.path.basename(path)} is built for {img.arch}, expected {arch}")
        ggml_exports |= {n for n in img.exports if is_ggml_name(n)}
    if "ggml_init" not in ggml_exports:
        errors.append(f"{runtime_dir}: could not read ggml exports (ggml_init missing)")

    lib_name, jni_name = f"kggml_{engine}.dll", f"kggml_{engine}_jni.dll"
    lib_path, jni_path = os.path.join(engine_dir, lib_name), os.path.join(engine_dir, jni_name)
    for path in (lib_path, jni_path):
        if not os.path.isfile(path):
            errors.append(f"{path} not found")
    if errors:
        return errors

    lib = PeImage(lib_path)
    if lib.arch != arch:
        errors.append(f"{lib_name} is built for {lib.arch}, expected {arch}")
    required_imports = REQUIRED_IMPORTS.get(engine, RUNTIME_DLLS)
    for dll in required_imports:
        if dll not in lib.imports:
            errors.append(f"{lib_name} does not import {dll} (not linked dynamically against :kggml-runtime)")
    ggml_imported = [
        f for dll, funcs in lib.imports.items() if dll.startswith("ggml") for f in funcs if is_ggml_name(f)
    ]
    if not ggml_imported:
        errors.append(f"{lib_name} imports no ggml_* / gguf_* function from the runtime's ggml DLLs")
    dups = sorted(n for n in lib.exports if is_ggml_name(n))
    if dups:
        shared = sorted(set(dups) & ggml_exports)
        errors.append(
            f"{lib_name} exports {len(dups)} ggml_* / gguf_* name(s) ({len(shared)} also exported by the "
            f"runtime; embedded ggml copy): {', '.join(dups[:10])}"
        )
    foreign = sorted(n for n in lib.exports if n.startswith(FOREIGN_PREFIXES[engine]))
    if foreign:
        errors.append(f"{lib_name} exports another engine's API: {', '.join(foreign[:10])}")
    for sym in REQUIRED_EXPORTS[engine]:
        if sym not in lib.exports:
            errors.append(f"{lib_name} does not export {sym}")
    hooks = sorted(n for n in lib.exports if n.startswith(f"kggml_{engine}_test_"))
    if hooks:
        errors.append(f"{lib_name} exports test hooks (release build): {', '.join(hooks[:5])}")

    jni = PeImage(jni_path)
    if jni.arch != arch:
        errors.append(f"{jni_name} is built for {jni.arch}, expected {arch}")
    if lib_name not in jni.imports:
        errors.append(f"{jni_name} does not import {lib_name}")
    if JNI_ENTRY[engine] not in jni.exports:
        errors.append(f"{jni_name} does not export {JNI_ENTRY[engine]}")
    non_jni = sorted(n for n in jni.exports if not n.startswith(("Java_", "JNI_On")))
    if non_jni:
        errors.append(f"{jni_name} exports non-JNI symbols: {', '.join(non_jni[:10])}")

    errors += hardening_errors(lib, arch) + hardening_errors(jni, arch)

    if not errors:
        print(
            f"ok   {lib_name} ({arch}): imports {', '.join(required_imports)} ({len(ggml_imported)} ggml functions), "
            f"{len(lib.exports)} exports, no ggml copy"
        )
        print(f"ok   {jni_name} ({arch}): imports {lib_name}, {len(jni.exports)} JNI exports")
    return errors


# Defined only by :kggml-runtime's ggml (core, CPU backend, registry); a GPU add-on exporting one carries a ggml copy.
GGML_CORE_EXPORTS = ("ggml_init", "ggml_free", "ggml_backend_cpu_init", "ggml_backend_reg_count", "gguf_init_from_file")


def audit_gpu_addon(path, loader, arch):
    if not os.path.isfile(path):
        return [f"{path} not found"]
    errors = []
    name = os.path.basename(path)
    img = PeImage(path)
    if img.arch != arch:
        errors.append(f"{name} is built for {img.arch}, expected {arch}")
    if "ggml_backend_init" not in img.exports:
        errors.append(f"{name} does not export ggml_backend_init (not a GGML_BACKEND_DL module)")
    base = [f for f in img.imports.get("ggml-base.dll", []) if is_ggml_name(f)]
    if not base:
        errors.append(f"{name} imports no ggml_* function from ggml-base.dll (ggml must be shared with :kggml-runtime)")
    if loader.lower() not in img.imports:
        errors.append(f"{name} does not import the API loader {loader}")
    linked = sorted(d for d in img.imports if d == "ggml.dll" or d.startswith("ggml-cpu"))
    if linked:
        errors.append(f"{name} imports {', '.join(linked)} (the registry and CPU backend belong to :kggml-runtime)")
    errors += hardening_errors(img, arch)
    core = sorted(n for n in img.exports if n in GGML_CORE_EXPORTS)
    if core:
        errors.append(
            f"{name} exports ggml core / CPU backend / registry symbols (embedded ggml copy): {', '.join(core)}"
        )
    if not errors:
        print(
            f"ok   {name} ({arch}): exports ggml_backend_init, imports ggml-base.dll ({len(base)} ggml functions) "
            f"and {loader.lower()}; imports: {', '.join(sorted(img.imports))}"
        )
    return errors


def main(argv):
    arch = "aarch64"
    args = list(argv)
    if "--arch" in args:
        i = args.index("--arch")
        if i + 1 >= len(args):
            print(__doc__.strip(), file=sys.stderr)
            return 2
        arch = args[i + 1]
        del args[i : i + 2]
    if len(args) >= 2 and args[0] == "hardening" and arch in PE_MACHINES.values():
        try:
            errors = audit_hardening(args[1:], arch)
        except PeError as e:
            errors = [str(e)]
        except (OSError, struct.error) as e:
            errors = [f"cannot read PE image: {e}"]
        for message in errors:
            print(f"FAIL hardening: {message}", file=sys.stderr)
        if not errors:
            print(f"audit-pe-linkage: hardening ({arch}) OK")
        return 1 if errors else 0
    if len(args) == 3 and args[0] == "gpu-addon" and arch in PE_MACHINES.values():
        try:
            errors = audit_gpu_addon(args[1], args[2], arch)
        except PeError as e:
            errors = [str(e)]
        except (OSError, struct.error) as e:
            errors = [f"cannot read PE image: {e}"]
        for message in errors:
            print(f"FAIL gpu-addon: {message}", file=sys.stderr)
        if not errors:
            print(f"audit-pe-linkage: gpu-addon {os.path.basename(args[1])} ({arch}) OK")
        return 1 if errors else 0
    if len(args) != 3 or args[0] not in REQUIRED_EXPORTS or arch not in PE_MACHINES.values():
        print(__doc__.strip(), file=sys.stderr)
        return 2
    engine, engine_dir, runtime_dir = args
    try:
        errors = audit(engine, engine_dir, runtime_dir, arch)
    except PeError as e:
        errors = [str(e)]
    except (OSError, struct.error) as e:
        errors = [f"cannot read PE image: {e}"]
    for message in errors:
        print(f"FAIL {engine}: {message}", file=sys.stderr)
    if not errors:
        print(f"audit-pe-linkage: {engine} ({arch}) OK")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
