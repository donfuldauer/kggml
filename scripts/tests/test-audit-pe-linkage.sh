#!/usr/bin/env bash
# Regression test for scripts/ci/audit_pe_linkage.py with synthetic PE32+ DLLs (import + export tables; issue #155).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.9
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

# dll <out> <x86_64|aarch64> <exports comma-separated|-> [<import.dll>=<f1>,<f2> ...]: a PE32+ image with one
# .rdata section holding the export directory, the import descriptors, their thunks and the name strings. It is
# hardened like a KGGML_HARDENING build (ASLR, DEP, /guard:cf, /CETCOMPAT, #204) unless PE_HARDENING is "none",
# "no-cfg" (no /guard:cf) or "no-cet" (no /CETCOMPAT debug entry).
dll() {
  PE_HARDENING="${PE_HARDENING:-full}" kggml_python - "$@" <<'PY'
import os, struct, sys
out, arch, exports = sys.argv[1:4]
imports = [(a.split("=", 1)[0], [f for f in a.split("=", 1)[1].split(",") if f]) for a in sys.argv[4:]]
exports = [] if exports == "-" else sorted(exports.split(","))
SEC_RVA, SEC_RAW = 0x1000, 0x400
body = bytearray()
def put(b):
    off = len(body); body.extend(b)
    while len(body) % 8: body.append(0)
    return SEC_RVA + off
def cstr(s): return put(s.encode() + b"\0")
export_rva = export_size = 0
if exports:
    name_rvas = [cstr(n) for n in exports]
    names = put(b"".join(struct.pack("<I", r) for r in name_rvas))
    ords = put(b"".join(struct.pack("<H", i) for i in range(len(exports))))
    funcs = put(b"".join(struct.pack("<I", 0x2000 + i) for i in range(len(exports))))
    dll_name = cstr("fake.dll")
    export_rva = put(struct.pack("<IIHHIIIIIII", 0, 0, 0, 0, dll_name, 1, len(exports), len(exports), funcs, names, ords))
    export_size = 40
import_rva = import_size = 0
if imports:
    descs = []
    for name, fns in imports:
        hints = [put(struct.pack("<H", 0) + f.encode() + b"\0") for f in fns]
        thunks = put(b"".join(struct.pack("<Q", h) for h in hints) + struct.pack("<Q", 0))
        descs.append((thunks, cstr(name)))
    import_rva = put(b"".join(struct.pack("<IIIII", t, 0, 0, n, t) for t, n in descs) + bytes(20))
    import_size = 20 * (len(descs) + 1)
hardening = os.environ["PE_HARDENING"]
debug_rva = debug_size = 0
if hardening not in ("none", "no-cet"):
    data_rva = put(struct.pack("<I", 1))  # IMAGE_DLLCHARACTERISTICS_EX_CET_COMPAT
    data_raw = SEC_RAW + (data_rva - SEC_RVA)
    debug_rva = put(struct.pack("<IIHHIIII", 0, 0, 0, 0, 20, 4, data_rva, data_raw))
    debug_size = 28
dll_chars = 0 if hardening == "none" else 0x0040 | 0x0020 | 0x0100 | (0 if hardening == "no-cfg" else 0x4000)
pe = 0x80
opt_size = 112 + 16 * 8
head = bytearray(SEC_RAW)
head[:2] = b"MZ"; head[0x3C:0x40] = struct.pack("<I", pe)
head[pe:pe + 4] = b"PE\0\0"
machine = {"x86_64": 0x8664, "aarch64": 0xAA64}[arch]
head[pe + 4:pe + 24] = struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, opt_size, 0x2022)
opt = pe + 24
head[opt:opt + 2] = struct.pack("<H", 0x20B)
head[opt + 70:opt + 72] = struct.pack("<H", dll_chars)
head[opt + 112 + 6 * 8:opt + 112 + 7 * 8] = struct.pack("<II", debug_rva, debug_size)
head[opt + 108:opt + 112] = struct.pack("<I", 16)
head[opt + 112:opt + 120] = struct.pack("<II", export_rva, export_size)
head[opt + 120:opt + 128] = struct.pack("<II", import_rva, import_size)
sec = opt + opt_size
head[sec:sec + 40] = b".rdata\0\0" + struct.pack("<IIIIIIHHI", len(body), SEC_RVA, len(body), SEC_RAW, 0, 0, 0, 0, 0x40000040)
open(out, "wb").write(bytes(head) + bytes(body))
PY
}

runtime() { # <dir> <arch>
  mkdir -p "$1"
  dll "$1/ggml-base.dll" "$2" ggml_init,ggml_free,gguf_init_from_file
  dll "$1/ggml.dll" "$2" ggml_backend_dev_count,ggml_backend_dev_get ggml-base.dll=ggml_init
  dll "$1/ggml-cpu.dll" "$2" ggml_backend_cpu_reg ggml-base.dll=ggml_init
  dll "$1/kggml_runtime.dll" "$2" kggml_runtime_init ggml.dll=ggml_backend_dev_count
}
RUNTIME_IMPORTS=("ggml-base.dll=ggml_init,ggml_free" ggml.dll=ggml_backend_dev_count kggml_runtime.dll=kggml_runtime_init
  KERNEL32.dll=GetProcAddress)
WHISPER_EXPORTS=whisper_full_with_state,whisper_init_from_file_with_params_no_state,kggml_whisper_transcribe,kggml_whisper_request_abort,kggml_whisper_pcm_to_whisper
JNI_WHISPER=Java_com_donfuldauer_kggml_whisper_KggmlWhisperJni_nativeTranscribe,JNI_OnLoad

fails=0
expect() { # name want args...
  local name="$1" want="$2"
  shift 2
  set +e
  kggml_python "${REPO_ROOT}/scripts/ci/audit_pe_linkage.py" "$@" >"$T/out" 2>&1
  local got=$?
  set -e
  if [[ $got -eq $want ]]; then echo "ok   $name (exit $got)"; else
    echo "FAIL $name: want $want got $got"
    cat "$T/out"
    fails=$((fails + 1))
  fi
  if [[ $want -eq 1 && -n "${EXPECT_MSG:-}" ]] && ! grep -qF -- "${EXPECT_MSG}" "$T/out"; then
    echo "FAIL $name: output lacks '${EXPECT_MSG}'"
    cat "$T/out"
    fails=$((fails + 1))
  fi
}
# engine <case> <arch> <lib exports> <jni exports> [lib imports...]: engine bin dir with kggml_whisper(_jni).dll.
engine() {
  local d="$T/$1/bin" arch="$2" exports="$3" jni_exports="$4"
  shift 4
  mkdir -p "$d"
  dll "$d/kggml_whisper.dll" "$arch" "$exports" "$@"
  dll "$d/kggml_whisper_jni.dll" "$arch" "$jni_exports" kggml_whisper.dll=kggml_whisper_transcribe KERNEL32.dll=Sleep
}

runtime "$T/rt-arm64" aarch64
runtime "$T/rt-x64" x86_64

engine good aarch64 "$WHISPER_EXPORTS" "$JNI_WHISPER" "${RUNTIME_IMPORTS[@]}"
expect good 0 whisper "$T/good/bin" "$T/rt-arm64"
expect good-explicit-arch 0 whisper "$T/good/bin" "$T/rt-arm64" --arch aarch64
EXPECT_MSG="built for aarch64, expected x86_64" expect wrong-arch-requested 1 whisper "$T/good/bin" "$T/rt-arm64" --arch x86_64
EXPECT_MSG="ggml-base.dll is built for x86_64" expect runtime-wrong-arch 1 whisper "$T/good/bin" "$T/rt-x64"

engine x64 x86_64 "$WHISPER_EXPORTS" "$JNI_WHISPER" "${RUNTIME_IMPORTS[@]}"
expect x64-good 0 whisper "$T/x64/bin" "$T/rt-x64" --arch x86_64
EXPECT_MSG="kggml_whisper.dll is built for x86_64" expect engine-wrong-arch 1 whisper "$T/x64/bin" "$T/rt-arm64"

engine static aarch64 "$WHISPER_EXPORTS,ggml_init,gguf_init_from_file" "$JNI_WHISPER" "${RUNTIME_IMPORTS[@]}"
EXPECT_MSG="embedded ggml copy" expect embedded-ggml 1 whisper "$T/static/bin" "$T/rt-arm64"

engine nobase aarch64 "$WHISPER_EXPORTS" "$JNI_WHISPER" ggml.dll=ggml_backend_dev_count kggml_runtime.dll=kggml_runtime_init
EXPECT_MSG="does not import ggml-base.dll" expect no-ggml-base-import 1 whisper "$T/nobase/bin" "$T/rt-arm64"

engine noggmlfn aarch64 "$WHISPER_EXPORTS" "$JNI_WHISPER" ggml-base.dll=foo ggml.dll=bar kggml_runtime.dll=kggml_runtime_init
EXPECT_MSG="imports no ggml_" expect no-ggml-functions 1 whisper "$T/noggmlfn/bin" "$T/rt-arm64"

engine missingsym aarch64 "whisper_full_with_state,kggml_whisper_transcribe" "$JNI_WHISPER" "${RUNTIME_IMPORTS[@]}"
EXPECT_MSG="does not export kggml_whisper_request_abort" expect missing-export 1 whisper "$T/missingsym/bin" "$T/rt-arm64"

engine foreign aarch64 "$WHISPER_EXPORTS,llama_decode" "$JNI_WHISPER" "${RUNTIME_IMPORTS[@]}"
EXPECT_MSG="another engine's API" expect foreign-engine 1 whisper "$T/foreign/bin" "$T/rt-arm64"

engine hooks aarch64 "$WHISPER_EXPORTS,kggml_whisper_test_force_error" "$JNI_WHISPER" "${RUNTIME_IMPORTS[@]}"
EXPECT_MSG="test hooks" expect test-hooks 1 whisper "$T/hooks/bin" "$T/rt-arm64"

engine jnileak aarch64 "$WHISPER_EXPORTS" "$JNI_WHISPER,kggml_internal_helper" "${RUNTIME_IMPORTS[@]}"
EXPECT_MSG="exports non-JNI symbols" expect jni-non-jni-export 1 whisper "$T/jnileak/bin" "$T/rt-arm64"

# llama_mtmd (issue #450): kggml-llama-multimodal's DLL imports kggml_llama.dll + ggml-base.dll, exports libmtmd.
MTMD_EXPORTS="mtmd_init_from_file,mtmd_tokenize,mtmd_helper_bitmap_init_from_buf,kggml_llama_mtmd_version"
MTMD_EXPORTS+=",kggml_llama_mtmd_check_engine,kggml_llama_mtmd_tokenize,kggml_llama_mtmd_eval_chunks"
MTMD_EXPORTS+=",kggml_llama_mtmd_chunks_free"
JNI_MTMD="Java_com_donfuldauer_kggml_llama_multimodal_KggmlLlamaMtmdJni_nativeMtmdEvalChunks,JNI_OnLoad"
# mtmd <case> <lib exports> [lib imports...]: bin dir with kggml_llama_mtmd(_jni).dll.
mtmd() {
  local d="$T/$1/bin" exports="$2"
  shift 2
  mkdir -p "$d"
  dll "$d/kggml_llama_mtmd.dll" aarch64 "$exports" "$@"
  dll "$d/kggml_llama_mtmd_jni.dll" aarch64 "$JNI_MTMD" kggml_llama_mtmd.dll=kggml_llama_mtmd_tokenize
}
mtmd mtmd-good "$MTMD_EXPORTS" ggml-base.dll=ggml_init kggml_llama.dll=llama_decode
expect mtmd-good 0 llama_mtmd "$T/mtmd-good/bin" "$T/rt-arm64"
mtmd mtmd-nollama "$MTMD_EXPORTS" ggml-base.dll=ggml_init
EXPECT_MSG="does not import kggml_llama.dll" expect mtmd-no-engine-import 1 llama_mtmd "$T/mtmd-nollama/bin" "$T/rt-arm64"
mtmd mtmd-copy "$MTMD_EXPORTS,llama_decode" ggml-base.dll=ggml_init kggml_llama.dll=llama_decode
EXPECT_MSG="another engine's API" expect mtmd-llama-copy 1 llama_mtmd "$T/mtmd-copy/bin" "$T/rt-arm64"

# llama_agent (issue #407): kggml-llama-agent's DLL imports kggml_llama.dll + ggml-base.dll, exports only its C ABI.
AGENT_EXPORTS="kggml_llama_agent_version,kggml_llama_agent_check_engine,kggml_llama_agent_last_error"
AGENT_EXPORTS+=",kggml_llama_agent_templates_init,kggml_llama_agent_session_init,kggml_llama_agent_session_feed"
AGENT_EXPORTS+=",kggml_llama_agent_session_message"
JNI_AGENT="Java_com_donfuldauer_kggml_llama_agent_KggmlLlamaAgentJni_nativeSessionFeed,JNI_OnLoad"
# agent <case> <lib exports> [lib imports...]: bin dir with kggml_llama_agent(_jni).dll.
agent() {
  local d="$T/$1/bin" exports="$2"
  shift 2
  mkdir -p "$d"
  dll "$d/kggml_llama_agent.dll" aarch64 "$exports" "$@"
  dll "$d/kggml_llama_agent_jni.dll" aarch64 "$JNI_AGENT" kggml_llama_agent.dll=kggml_llama_agent_session_feed
}
agent agent-good "$AGENT_EXPORTS" ggml-base.dll=ggml_abort kggml_llama.dll=llama_vocab_n_tokens
expect agent-good 0 llama_agent "$T/agent-good/bin" "$T/rt-arm64"
agent agent-chat-leak "$AGENT_EXPORTS,common_chat_parse" ggml-base.dll=ggml_abort kggml_llama.dll=llama_vocab_n_tokens
EXPECT_MSG="another engine's API" expect agent-chat-layer-export 1 llama_agent "$T/agent-chat-leak/bin" "$T/rt-arm64"
agent agent-nollama "$AGENT_EXPORTS" ggml-base.dll=ggml_abort
EXPECT_MSG="does not import kggml_llama.dll" expect agent-no-engine-import 1 llama_agent "$T/agent-nollama/bin" "$T/rt-arm64"

# transcribe_fastconformer (issue #403): kggml-transcribe-fastconformer's DLL imports kggml_transcribe.dll (transcribe.cpp's
# scaffolding) + ggml-base.dll and exports only its C ABI.
FC_EXPORTS="kggml_transcribe_fastconformer_install,kggml_transcribe_fastconformer_version"
FC_EXPORTS+=",kggml_transcribe_fastconformer_family"
JNI_FC="Java_com_donfuldauer_kggml_transcribe_fastconformer_KggmlTranscribeFastConformerJni_nativeInstall,JNI_OnLoad"
# fastconformer <case> <lib exports> [lib imports...]: bin dir with kggml_transcribe_fastconformer(_jni).dll.
fastconformer() {
  local d="$T/$1/bin" exports="$2"
  shift 2
  mkdir -p "$d"
  dll "$d/kggml_transcribe_fastconformer.dll" aarch64 "$exports" "$@"
  dll "$d/kggml_transcribe_fastconformer_jni.dll" aarch64 "$JNI_FC" \
    kggml_transcribe_fastconformer.dll=kggml_transcribe_fastconformer_install
}
FC_IMPORTS=(ggml-base.dll=ggml_graph_compute kggml_transcribe.dll=transcribe_status_string)
fastconformer fc-good "$FC_EXPORTS" "${FC_IMPORTS[@]}"
expect fc-good 0 transcribe_fastconformer "$T/fc-good/bin" "$T/rt-arm64"
fastconformer fc-noengine "$FC_EXPORTS" ggml-base.dll=ggml_graph_compute
EXPECT_MSG="does not import kggml_transcribe.dll" expect fc-no-engine-import 1 transcribe_fastconformer \
  "$T/fc-noengine/bin" "$T/rt-arm64"
fastconformer fc-scaffolding "$FC_EXPORTS,transcribe_status_string" "${FC_IMPORTS[@]}"
EXPECT_MSG="another engine's API" expect fc-scaffolding-export 1 transcribe_fastconformer "$T/fc-scaffolding/bin" \
  "$T/rt-arm64"
fastconformer fc-cxx "$FC_EXPORTS,?run@parakeet@transcribe@@YAHXZ" "${FC_IMPORTS[@]}"
EXPECT_MSG="another engine's API" expect fc-cxx-export 1 transcribe_fastconformer "$T/fc-cxx/bin" "$T/rt-arm64"

engine jnientry aarch64 "$WHISPER_EXPORTS" "JNI_OnLoad" "${RUNTIME_IMPORTS[@]}"
EXPECT_MSG="does not export Java_com_donfuldauer_kggml_whisper" expect jni-entry-missing 1 whisper "$T/jnientry/bin" "$T/rt-arm64"

# Hardening (#204): ASLR + DEP everywhere, plus /guard:cf and /CETCOMPAT on x86_64.
PE_HARDENING=none engine soft aarch64 "$WHISPER_EXPORTS" "$JNI_WHISPER" "${RUNTIME_IMPORTS[@]}"
EXPECT_MSG="missing DYNAMIC_BASE, HIGH_ENTROPY_VA, NX_COMPAT" expect unhardened-engine 1 whisper "$T/soft/bin" "$T/rt-arm64"
PE_HARDENING=no-cfg engine nocfg aarch64 "$WHISPER_EXPORTS" "$JNI_WHISPER" "${RUNTIME_IMPORTS[@]}"
expect arm64-without-cfg 0 whisper "$T/nocfg/bin" "$T/rt-arm64"
mkdir -p "$T/hard"
dll "$T/hard/good.dll" x86_64 ggml_x
PE_HARDENING=no-cfg dll "$T/hard/nocfg.dll" x86_64 ggml_x
PE_HARDENING=no-cet dll "$T/hard/nocet.dll" x86_64 ggml_x
expect hardening-good 0 hardening "$T/hard/good.dll" --arch x86_64
EXPECT_MSG="GUARD_CF (/guard:cf)" expect hardening-no-cfg 1 hardening "$T/hard/nocfg.dll" --arch x86_64
EXPECT_MSG="CET_COMPAT (/CETCOMPAT)" expect hardening-no-cet 1 hardening "$T/hard/nocet.dll" --arch x86_64
EXPECT_MSG="nocet.dll is not hardened" expect hardening-dir 1 hardening "$T/hard" --arch x86_64
mkdir -p "$T/empty"
EXPECT_MSG="no DLLs found" expect hardening-empty 1 hardening "$T/empty" --arch x86_64

engine jniimport aarch64 "$WHISPER_EXPORTS" "$JNI_WHISPER" "${RUNTIME_IMPORTS[@]}"
dll "$T/jniimport/bin/kggml_whisper_jni.dll" aarch64 "$JNI_WHISPER" KERNEL32.dll=Sleep
EXPECT_MSG="does not import kggml_whisper.dll" expect jni-not-linked 1 whisper "$T/jniimport/bin" "$T/rt-arm64"

mkdir -p "$T/nojni/bin"
dll "$T/nojni/bin/kggml_whisper.dll" aarch64 "$WHISPER_EXPORTS" "${RUNTIME_IMPORTS[@]}"
EXPECT_MSG="kggml_whisper_jni.dll not found" expect jni-missing 1 whisper "$T/nojni/bin" "$T/rt-arm64"
mkdir -p "$T/noruntime"
EXPECT_MSG="no ggml*.dll" expect runtime-missing 1 whisper "$T/good/bin" "$T/noruntime"
mkdir -p "$T/notpe/bin"
echo "not a dll" >"$T/notpe/bin/kggml_whisper.dll"
cp "$T/good/bin/kggml_whisper_jni.dll" "$T/notpe/bin/"
EXPECT_MSG="not a PE image" expect not-pe 1 whisper "$T/notpe/bin" "$T/rt-arm64"
expect unknown-engine 2 bert "$T/good/bin" "$T/rt-arm64"
expect missing-args 2 whisper "$T/good/bin"
expect bad-arch 2 whisper "$T/good/bin" "$T/rt-arm64" --arch riscv64

# gpu-addon (issue #92): the desktop ggml-vulkan.dll module.
VK_IMPORTS=("ggml-base.dll=ggml_backend_reg_dev_get,ggml_new_tensor" vulkan-1.dll=vkGetInstanceProcAddr KERNEL32.dll=Sleep)
mkdir -p "$T/vk"
dll "$T/vk/good.dll" x86_64 ggml_backend_init,ggml_backend_vk_reg "${VK_IMPORTS[@]}"
expect addon-good 0 gpu-addon "$T/vk/good.dll" vulkan-1.dll --arch x86_64
EXPECT_MSG="built for x86_64, expected aarch64" expect addon-wrong-arch 1 gpu-addon "$T/vk/good.dll" vulkan-1.dll
dll "$T/vk/noinit.dll" x86_64 ggml_backend_vk_reg "${VK_IMPORTS[@]}"
EXPECT_MSG="does not export ggml_backend_init" expect addon-no-entry 1 gpu-addon "$T/vk/noinit.dll" vulkan-1.dll --arch x86_64
dll "$T/vk/nobase.dll" x86_64 ggml_backend_init vulkan-1.dll=vkGetInstanceProcAddr
EXPECT_MSG="imports no ggml_* function from ggml-base.dll" expect addon-no-base 1 gpu-addon "$T/vk/nobase.dll" vulkan-1.dll --arch x86_64
dll "$T/vk/noloader.dll" x86_64 ggml_backend_init ggml-base.dll=ggml_new_tensor
EXPECT_MSG="does not import the API loader vulkan-1.dll" expect addon-no-loader 1 gpu-addon "$T/vk/noloader.dll" vulkan-1.dll --arch x86_64
dll "$T/vk/cpu.dll" x86_64 ggml_backend_init "${VK_IMPORTS[@]}" ggml-cpu.dll=ggml_backend_cpu_reg
EXPECT_MSG="imports ggml-cpu.dll" expect addon-links-cpu 1 gpu-addon "$T/vk/cpu.dll" vulkan-1.dll --arch x86_64
dll "$T/vk/copy.dll" x86_64 ggml_backend_init,ggml_init,ggml_backend_reg_count "${VK_IMPORTS[@]}"
EXPECT_MSG="embedded ggml copy" expect addon-ggml-copy 1 gpu-addon "$T/vk/copy.dll" vulkan-1.dll --arch x86_64
EXPECT_MSG="not found" expect addon-missing 1 gpu-addon "$T/vk/absent.dll" vulkan-1.dll --arch x86_64
expect addon-missing-args 2 gpu-addon "$T/vk/good.dll"

if [[ $fails -eq 0 ]]; then
  echo "audit-pe-linkage: all tests passed"
else
  echo "audit-pe-linkage: $fails failure(s)"
  exit 1
fi
