#!/usr/bin/env bash
# Cross-compiles the :kggml-transcribe native layer (transcribe.cpp + Kggml C ABI) for Android (arm64-v8a, x86_64).
#
# Links against the :kggml-runtime Android builds in <repo>/build/native-android-<abi> (built first with
# kggml-runtime/native/scripts/build-android.sh when missing). Outputs an unversioned libkggml_transcribe.so and
# libkggml_transcribe_jni.so (JNI bridge of TranscribeEngine) per ABI under
# <repo>/build/native-transcribe-android-<abi>/lib and stages them in
# <repo>/build/native-android-transcribe-jniLibs/<abi>/ (the :kggml-transcribe AAR jniLibs; the runtime libraries stay
# in build/native-android-jniLibs so no .so is packaged by two AARs). The FastConformer add-on
# (libkggml_transcribe_fastconformer.so + its JNI bridge, #403) is staged in
# <repo>/build/native-android-transcribe-fastconformer-jniLibs/<abi>/ (the :kggml-transcribe-fastconformer AAR jniLibs).
#
# Requires ANDROID_NDK_HOME (or ANDROID_NDK_ROOT / ANDROID_HOME/ndk/<latest>).
# Usage: kggml-transcribe/native/scripts/build-android.sh [abi ...]   (default: arm64-v8a x86_64)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${NATIVE_DIR}/../.." && pwd)"
SUBMODULE="kggml-transcribe/native/third_party/transcribe.cpp"

if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
  if [[ -n "${ANDROID_NDK_ROOT:-}" ]]; then
    export ANDROID_NDK_HOME="${ANDROID_NDK_ROOT}"
  elif [[ -n "${ANDROID_HOME:-}" && -d "${ANDROID_HOME}/ndk" ]]; then
    ANDROID_NDK_HOME="$(find "${ANDROID_HOME}/ndk" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)"
    export ANDROID_NDK_HOME
  fi
fi
if [[ ! -f "${ANDROID_NDK_HOME:-}/build/cmake/android.toolchain.cmake" ]]; then
  echo "ANDROID_NDK_HOME does not point to an NDK (missing build/cmake/android.toolchain.cmake)" >&2
  exit 1
fi

# Only this submodule (transcribe.cpp vendors its ggml in-tree; it is never compiled).
if [[ ! -f "${REPO_ROOT}/${SUBMODULE}/src/transcribe.cpp" ]]; then
  echo "transcribe.cpp submodule missing; running: git submodule update --init ${SUBMODULE}" >&2
  git -C "${REPO_ROOT}" submodule update --init "${SUBMODULE}"
fi

abis=("$@")
[[ ${#abis[@]} -gt 0 ]] || abis=(arm64-v8a x86_64)
jobs="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

missing=()
for abi in "${abis[@]}"; do
  [[ -f "${REPO_ROOT}/build/native-android-${abi}/kggml-runtime-config.cmake" ]] || missing+=("${abi}")
done
if [[ ${#missing[@]} -gt 0 ]]; then
  echo "==> :kggml-runtime Android build missing for ${missing[*]}; building it first"
  "${REPO_ROOT}/kggml-runtime/native/scripts/build-android.sh" "${missing[@]}"
fi

for abi in "${abis[@]}"; do
  preset="android-${abi}"
  echo "==> ${preset}"
  cmake -S "${NATIVE_DIR}" --preset "${preset}"
  cmake --build "${REPO_ROOT}/build/native-transcribe-${preset}" -j "${jobs}"
  out="${REPO_ROOT}/build/native-android-transcribe-jniLibs/${abi}"
  mkdir -p "${out}"
  cp "${REPO_ROOT}/build/native-transcribe-${preset}/lib/libkggml_transcribe.so" "${out}/"
  cp "${REPO_ROOT}/build/native-transcribe-${preset}/lib/libkggml_transcribe_jni.so" "${out}/"
  # The FastConformer add-on (:kggml-transcribe-fastconformer, #403) gets its own jniLibs: its AAR packages only these.
  addon_out="${REPO_ROOT}/build/native-android-transcribe-fastconformer-jniLibs/${abi}"
  mkdir -p "${addon_out}"
  cp "${REPO_ROOT}/build/native-transcribe-${preset}/lib/libkggml_transcribe_fastconformer.so" "${addon_out}/"
  cp "${REPO_ROOT}/build/native-transcribe-${preset}/lib/libkggml_transcribe_fastconformer_jni.so" "${addon_out}/"
done

echo "==> libkggml_transcribe.so + libkggml_transcribe_jni.so staged under ${REPO_ROOT}/build/native-android-transcribe-jniLibs"
echo "==> libkggml_transcribe_fastconformer.so + its JNI bridge staged under ${REPO_ROOT}/build/native-android-transcribe-fastconformer-jniLibs"
