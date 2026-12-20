#!/usr/bin/env bash
# Runs every Android instrumented test suite (libraries + samples) on a connected device or emulator, with the real
# native libraries packaged into the APKs (-Pkggml.bundleNative=true) and required (-Pkggml.requireNative=true):
#   :kggml-{core-api,runtime,whisper,llama,diffusion,upscaler,transcribe,model-manager,audio}  commonTest + the native engine contracts on ART
#   :kggml-runtime-vulkan          the Android GPU add-on is found and registered (CPU fallback without a GPU)
#   :kggml-runtime-opencl          the OpenCL add-on is packaged; registered only on devices with OpenCL
#   :samples:kggml-showcase        Compose UI tests (fakes) + real-engine end-to-end UI tests
#   :samples:whisper-only-minimal  real WhisperEngine session tests + MainActivity Espresso tests
# Used by ./scripts/ci-local.sh (step `instrumented`) and by hand. Works on macOS, Linux and Windows (Git Bash) hosts.
#
# Usage: scripts/ci/run-android-instrumented.sh [extra Gradle args...]
#   A device must be connected (adb devices), or set KGGML_AVD=<avd name> to boot that emulator headless first
#   (it is shut down again at the end). The Android NDK is found like ci-local.sh does (ANDROID_NDK_HOME, else the
#   newest NDK under the SDK). The device ABI must be arm64-v8a or x86_64 (the ABIs build-android.sh produces).
#
# JNI misuse: the test APKs are debuggable, so ART runs them with CheckJNI on, the Android counterpart of the
# -Xcheck:jni the JVM test tasks use (#204): a JNI call with a pending exception, a wrong reference type or a JNI
# call inside a Get/Release*Critical region aborts the app with "JNI DETECTED ERROR IN APPLICATION", failing the run.
# Emulators enable CheckJNI for every app; on a physical device it applies to debuggable apps.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

sdk="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "${sdk}" && -f local.properties ]]; then sdk="$(sed -n 's/^sdk\.dir=//p' local.properties | tail -n 1)"; fi
[[ -n "${sdk}" && -d "${sdk}" ]] || {
  echo "Android SDK not found (set ANDROID_HOME)" >&2
  exit 2
}
export ANDROID_HOME="${sdk}"
exe=""
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) exe=".exe" ;; esac
adb="${sdk}/platform-tools/adb${exe}"
[[ -x "${adb}" ]] || adb="$(command -v adb || true)"
[[ -n "${adb}" ]] || {
  echo "adb not found (install platform-tools)" >&2
  exit 2
}

is_ndk() { [[ -n "$1" && -f "$1/build/cmake/android.toolchain.cmake" ]]; }
if ! is_ndk "${ANDROID_NDK_HOME:-}"; then
  # Unset, or stale (e.g. a shell profile pointing at an uninstalled NDK): use the newest NDK under the SDK.
  [[ -n "${ANDROID_NDK_HOME:-}" ]] && echo "ANDROID_NDK_HOME=${ANDROID_NDK_HOME} is not an NDK; looking under ${sdk}/ndk" >&2
  unset ANDROID_NDK_HOME
  if [[ -d "${sdk}/ndk" ]]; then
    candidate="$(find "${sdk}/ndk" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)"
    if is_ndk "${candidate}"; then export ANDROID_NDK_HOME="${candidate}"; fi
  fi
  is_ndk "${ANDROID_NDK_HOME:-}" || {
    echo "Android NDK not found (install one under ${sdk}/ndk or set ANDROID_NDK_HOME)" >&2
    exit 2
  }
fi
echo "Android NDK: ${ANDROID_NDK_HOME}"

booted_pid=""
# shellcheck disable=SC2329 # invoked by the EXIT trap below
cleanup() {
  if [[ -n "${booted_pid}" ]]; then
    "${adb}" emu kill >/dev/null 2>&1 || true
    wait "${booted_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

device_count() { "${adb}" devices | awk 'NR > 1 && $2 == "device"' | wc -l | tr -d ' '; }

if [[ "$(device_count)" == 0 ]]; then
  if [[ -z "${KGGML_AVD:-}" ]]; then
    echo "No Android device connected. Connect one or set KGGML_AVD=<avd name> to boot an emulator." >&2
    exit 2
  fi
  emulator="${sdk}/emulator/emulator${exe}"
  [[ -x "${emulator}" ]] || {
    echo "emulator not found under ${sdk}/emulator" >&2
    exit 2
  }
  echo "Booting emulator ${KGGML_AVD} (headless)…"
  "${emulator}" -avd "${KGGML_AVD}" -no-window -no-audio -no-snapshot -no-boot-anim -gpu swiftshader_indirect &
  booted_pid=$!
  "${adb}" wait-for-device
  for _ in $(seq 1 120); do
    [[ "$("${adb}" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" == 1 ]] && break
    sleep 5
  done
  [[ "$("${adb}" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" == 1 ]] || {
    echo "emulator did not boot" >&2
    exit 1
  }
fi

abi="$("${adb}" shell getprop ro.product.cpu.abi | tr -d '\r')"
case "${abi}" in
  arm64-v8a | x86_64) echo "Device ABI: ${abi}" ;;
  *)
    echo "Unsupported device ABI '${abi}' (native libraries are built for arm64-v8a and x86_64)" >&2
    exit 2
    ;;
esac

rc=0
./gradlew --console=plain --continue \
  :kggml-core-api:connectedAndroidDeviceTest \
  :kggml-runtime:connectedAndroidDeviceTest \
  :kggml-runtime-vulkan:connectedAndroidDeviceTest \
  :kggml-runtime-opencl:connectedAndroidDeviceTest \
  :kggml-whisper:connectedAndroidDeviceTest \
  :kggml-llama:connectedAndroidDeviceTest \
  :kggml-llama-multimodal:connectedAndroidDeviceTest \
  :kggml-llama-agent:connectedAndroidDeviceTest \
  :kggml-diffusion:connectedAndroidDeviceTest \
  :kggml-diffusion-tokenizer-t5:connectedAndroidDeviceTest \
  :kggml-diffusion-tokenizer-umt5:connectedAndroidDeviceTest \
  :kggml-diffusion-tokenizer-qwen:connectedAndroidDeviceTest \
  :kggml-diffusion-tokenizer-mistral:connectedAndroidDeviceTest \
  :kggml-upscaler:connectedAndroidDeviceTest \
  :kggml-transcribe:connectedAndroidDeviceTest \
  :kggml-transcribe-fastconformer:connectedAndroidDeviceTest \
  :kggml-model-manager:connectedAndroidDeviceTest \
  :kggml-audio:connectedAndroidDeviceTest \
  -Pkggml.bundleNative=true -Pkggml.requireNative=true "$@" || rc=$?

# The samples against this checkout (an included build), with the native libraries built and packaged.
(cd "${REPO_ROOT}/samples/whisper-only-minimal" && ./gradlew --console=plain --continue \
  :connectedAndroidDeviceTest :androidApp:connectedDebugAndroidTest -Pkggml.sdk=checkout -Pkggml.bundleNative=true \
  -Pkggml.requireNative=true "$@") || rc=$?

(cd "${REPO_ROOT}/samples/kggml-showcase" && ./gradlew --console=plain --continue \
  :connectedAndroidDeviceTest :androidApp:connectedDebugAndroidTest -Pkggml.sdk=checkout -Pkggml.bundleNative=true \
  -Pkggml.requireNative=true "$@") || rc=$?

exit "${rc}"
