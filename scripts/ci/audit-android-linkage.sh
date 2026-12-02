#!/usr/bin/env bash
# Audits unversioned sonames and dynamic ggml linkage of the Android cross-compiled libraries, and the runtime-loaded
# ggml CPU backend modules (issue #159): every arm64-v8a variant (libggml-cpu-android_armv8.0_1.so ...) or the single
# x86_64 libggml-cpu.so, each linking libggml-base.so only, and no library with a NEEDED entry on any of them.
# Expects ./kggml-runtime/native/scripts/build-android.sh to have produced build/native-android-<abi>/lib.
# Shared by CI (.github/workflows/ci.yml Ubuntu job) and ./scripts/ci-local.sh.
#
# Usage: scripts/ci/audit-android-linkage.sh [abi ...]   (default: arm64-v8a x86_64)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
abis=("$@")
[[ ${#abis[@]} -gt 0 ]] || abis=(arm64-v8a x86_64)

fail() { echo "FAIL: $*" >&2; exit 1; }
contains() { grep -Eq -- "$2" <<<"$1"; }

for abi in "${abis[@]}"; do
  lib="${REPO_ROOT}/build/native-android-${abi}/lib"
  for so in libggml-base.so libggml.so libkggml_runtime.so libkggml_runtime_jni.so; do
    contains "$(readelf -d "${lib}/${so}")" "SONAME.*\[${so//./\\.}\]" || fail "${abi}: ${so} has wrong SONAME"
  done

  # CPU backend modules: loaded by file name (kggml_runtime_load_cpu_backend), never linked.
  case "${abi}" in
    arm64-v8a) expected_cpu=(android_armv8.0_1 android_armv8.2_1 android_armv8.2_2 android_armv8.6_1 android_armv9.0_1
                             android_armv9.2_1 android_armv9.2_2) ;;
    *) expected_cpu=("") ;;
  esac
  for variant in "${expected_cpu[@]}"; do
    so="libggml-cpu${variant:+-${variant}}.so"
    [[ -f "${lib}/${so}" ]] || fail "${abi}: CPU backend module ${so} missing"
    dyn="$(readelf -d "${lib}/${so}")"
    contains "${dyn}" 'NEEDED.*\[libggml-base\.so\]' || fail "${abi}: ${so} does not link libggml-base.so"
    if contains "${dyn}" 'NEEDED.*\[libggml(-cpu[^]]*)?\.so\]'; then fail "${abi}: ${so} links libggml / another CPU module"; fi
    defs="$(nm -D --defined-only "${lib}/${so}")"
    contains "${defs}" ' ggml_backend_init$' || fail "${abi}: ${so} is not a ggml backend module"
    contains "${defs}" ' ggml_backend_score$' || fail "${abi}: ${so} exports no ggml_backend_score"
  done
  for so in "${lib}"/*.so; do
    if contains "$(readelf -d "${so}")" 'NEEDED.*\[libggml-cpu[^]]*\.so\]'; then
      fail "${abi}: $(basename "${so}") links a ggml CPU backend module (it must be loaded at runtime)"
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
  echo "${abi}: OK"
done
