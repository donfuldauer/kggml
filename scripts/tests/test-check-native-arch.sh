#!/usr/bin/env bash
# Regression test for scripts/ci/check_native_arch.py with synthetic ELF / PE / Mach-O headers (issue #91).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/scripts/ci/python.sh"
kggml_require_python 3.9
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

# fake <out> <elf|pe|macho> <x86_64|aarch64>: a file with just enough header for the checker.
fake() {
  kggml_python - "$@" <<'PY'
import struct, sys
out, fmt, arch = sys.argv[1:4]
if fmt == "elf":
    data = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9) + struct.pack("<HH", 3, {"x86_64": 62, "aarch64": 183}[arch])
elif fmt == "pe":
    data = bytearray(0x80); data[:2] = b"MZ"; data[0x3C:0x40] = struct.pack("<I", 0x40)
    data[0x40:0x44] = b"PE\0\0"; data[0x44:0x46] = struct.pack("<H", {"x86_64": 0x8664, "aarch64": 0xAA64}[arch])
    data = bytes(data)
else:
    data = struct.pack("<II", 0xFEEDFACF, {"x86_64": 0x01000007, "aarch64": 0x0100000C}[arch]) + bytes(24)
open(out, "wb").write(data)
PY
}
# stage <case> <platform> <fmt> <arch> <names...>: kggml/native/<platform>/ with an index and fake binaries.
# INDEX=index-<engine>.txt stages an engine's index instead of the runtime's index.txt (issue #389).
stage() {
  local c="$1" p="$2" fmt="$3" arch="$4" index="${INDEX:-index.txt}"
  shift 4
  local d="$T/$c/kggml/native/$p"
  mkdir -p "$d"
  : >"$d/${index}"
  for n in "$@"; do
    echo "$n" >>"$d/${index}"
    fake "$d/$n" "$fmt" "$arch"
  done
}
fails=0
expect() { # name want args...
  local name="$1" want="$2"
  shift 2
  set +e
  kggml_python "${REPO_ROOT}/scripts/ci/check_native_arch.py" "$@" >"$T/out" 2>&1
  local got=$?
  set -e
  if [[ $got -eq $want ]]; then echo "ok   $name (exit $got)"; else
    echo "FAIL $name: want $want got $got"
    cat "$T/out"
    fails=$((fails + 1))
  fi
}

stage good linux-aarch64 elf aarch64 libggml-base.so.0 libkggml_runtime_jni.so
stage good windows-aarch64 pe aarch64 ggml-base.dll kggml_runtime_jni.dll
stage good macos-aarch64 macho aarch64 libggml-base.0.dylib libkggml_runtime_jni.dylib
stage good windows-x86_64 pe x86_64 ggml-base.dll kggml_runtime_jni.dll
expect all-staged 0 "$T/good"
expect one-platform 0 "$T/good" linux-aarch64
expect platform-dir 0 "$T/good/kggml/native/windows-aarch64"
stage wrongarch linux-aarch64 elf x86_64 libggml-base.so.0 libkggml_runtime_jni.so
expect wrong-arch 1 "$T/wrongarch"
stage wrongfmt windows-aarch64 elf aarch64 ggml-base.dll kggml_runtime_jni.dll
expect wrong-format 1 "$T/wrongfmt"
stage nojni linux-aarch64 elf aarch64 libggml-base.so.0
expect no-jni 1 "$T/nojni"
stage missing linux-aarch64 elf aarch64 libkggml_runtime_jni.so
echo "libggml.so.0" >>"$T/missing/kggml/native/linux-aarch64/index.txt"
expect missing-file 1 "$T/missing"
# Engine jars (issue #389): index-<engine>.txt, alone or next to the runtime's index.txt, must list kggml_<engine>_jni.
INDEX=index-llama.txt stage engine linux-x86_64 elf x86_64 libkggml_llama.so.0 libkggml_llama_jni.so
INDEX=index-whisper.txt stage engine windows-aarch64 pe aarch64 kggml_whisper.dll kggml_whisper_jni.dll
expect engine-only 0 "$T/engine"
expect engine-platform-dir 0 "$T/engine/kggml/native/linux-x86_64"
stage engine linux-x86_64 elf x86_64 libggml-base.so.0 libkggml_runtime_jni.so
expect engine-and-runtime 0 "$T/engine" linux-x86_64
INDEX=index-llama.txt stage enginenojni linux-x86_64 elf x86_64 libkggml_llama.so.0 libkggml_runtime_jni.so
expect engine-no-jni 1 "$T/enginenojni"
INDEX=index-diffusion.txt stage enginearch macos-aarch64 macho x86_64 libkggml_diffusion.0.dylib libkggml_diffusion_jni.dylib
expect engine-wrong-arch 1 "$T/enginearch"
# Add-on jars (#450): library names with underscores (index-llama_mtmd.txt, index-diffusion_vocab_t5.txt).
INDEX=index-llama_mtmd.txt stage addon windows-aarch64 pe aarch64 kggml_llama_mtmd.dll kggml_llama_mtmd_jni.dll
INDEX=index-diffusion_vocab_t5.txt stage addon linux-x86_64 elf x86_64 libkggml_diffusion_vocab_t5.so libkggml_diffusion_vocab_t5_jni.so
expect addon-only 0 "$T/addon"
expect addon-platform-dir 0 "$T/addon/kggml/native/windows-aarch64"
INDEX=index-llama_mtmd.txt stage addonnojni linux-x86_64 elf x86_64 libkggml_llama_mtmd.so libkggml_llama_jni.so
expect addon-no-jni 1 "$T/addonnojni"
INDEX=index-llama_mtmd.txt stage addonarch windows-aarch64 pe x86_64 kggml_llama_mtmd.dll kggml_llama_mtmd_jni.dll
expect addon-wrong-arch 1 "$T/addonarch"
mkdir -p "$T/empty"
expect nothing-staged 1 "$T/empty"
expect unstaged-platform 1 "$T/good" linux-x86_64

if [[ $fails -eq 0 ]]; then
  echo "check-native-arch: all tests passed"
else
  echo "check-native-arch: $fails failure(s)"
  exit 1
fi
