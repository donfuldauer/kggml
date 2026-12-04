#!/usr/bin/env bash
# Audits unversioned sonames and dynamic ggml linkage of the Android cross-compiled libraries, and the runtime-loaded
# ggml CPU backend modules.
# Expects ./kggml-runtime/native/scripts/build-android.sh to have produced build/native-android-<abi>/lib.
# Shared by CI (.github/workflows/ci.yml Ubuntu job) and ./scripts/ci-local.sh.
#
# Usage: scripts/ci/audit-android-linkage.sh [abi ...]   (default: arm64-v8a x86_64)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
abis=("$@")
[[ ${#abis[@]} -gt 0 ]] || abis=(arm64-v8a x86_64)

fail() {
  echo "FAIL: $*" >&2
  exit 1
}
contains() { grep -Eq -- "$2" <<<"$1"; }

# ggml CPU backend modules (GGML_BACKEND_DL, issue #159): every variant on arm64-v8a (the runtime loads the best one
# the CPU supports), one module on x86_64. Nothing may link them; the runtime dlopen()s them by file name.
cpu_modules() {
  case "$1" in
    arm64-v8a)
      for v in armv8.0_1 armv8.2_1 armv8.2_2 armv8.6_1 armv9.0_1 armv9.2_1 armv9.2_2; do
        echo "libggml-cpu-android_${v}.so"
      done
      ;;
    *) echo libggml-cpu.so ;;
  esac
}

for abi in "${abis[@]}"; do
  lib="${REPO_ROOT}/build/native-android-${abi}/lib"
  for so in libggml-base.so libggml.so libkggml_runtime.so libkggml_runtime_jni.so; do
    contains "$(readelf -d "${lib}/${so}")" "SONAME.*\[${so//./\\.}\]" || fail "${abi}: ${so} has wrong SONAME"
  done
  for so in $(cpu_modules "${abi}"); do
    [[ -f "${lib}/${so}" ]] || fail "${abi}: CPU backend module ${so} missing"
    dyn="$(readelf -d "${lib}/${so}")"
    if contains "${dyn}" 'SONAME.*\.so\.[0-9]'; then fail "${abi}: ${so} has a versioned SONAME"; fi
    contains "${dyn}" 'NEEDED.*\[libggml-base\.so\]' || fail "${abi}: ${so} does not link libggml-base.so"
    contains "$(nm -D --defined-only "${lib}/${so}")" ' ggml_backend_init$' \
      || fail "${abi}: ${so} does not export ggml_backend_init (not a ggml backend module)"
  done
  for so in "${lib}"/*.so; do
    if contains "$(readelf -d "${so}")" 'NEEDED.*\[libggml-cpu'; then
      fail "${abi}: $(basename "${so}") links a ggml CPU backend module (it must be loaded at run time)"
    fi
  done
  contains "$(readelf -d "${lib}/libkggml_runtime_jni.so")" 'NEEDED.*\[libkggml_runtime\.so\]' \
    || fail "${abi}: libkggml_runtime_jni.so does not link libkggml_runtime.so"
  contains "$(readelf -d "${lib}/libkggml_runtime.so")" 'NEEDED.*\[libggml\.so\]' \
    || fail "${abi}: libkggml_runtime.so does not link libggml.so"
  for so in libkggml_runtime.so libkggml_runtime_jni.so; do
    defs="$(nm -D --defined-only "${lib}/${so}")"
    if contains "${defs}" ' (ggml|gguf)_'; then
      grep -E ' (ggml|gguf)_' <<<"${defs}" >&2
      fail "${abi}: ${so} embeds ggml symbols"
    fi
  done
  # Hardening of every shipped library and CPU backend module (#204; scripts/ci/audit-hardening.sh).
  READELF="${READELF:-readelf}" "${REPO_ROOT}/scripts/ci/audit-hardening.sh" "${REPO_ROOT}/build/native-android-${abi}/lib"
  echo "${abi}: OK"
done
