#!/usr/bin/env bash
# Runs the device benchmark on an Android device or emulator exactly the way Sauce Labs Espresso runs it
# (.sauce/espresso.yml): installs the host app APK and the test APK, runs `am instrument` with the suite's testOptions as
# `-e` arguments, keeps logcat as device.log (Sauce Labs' artifact name) and summarizes it with
# scripts/bench/collect_results.py. A green run here predicts a green Sauce Labs run of the same two APKs.
#
# Usage: scripts/bench/run-android-apks.sh [--suite smoke|standard|full] [--models id,id] [--skip-backends A,B]
#                                          [--apk DIR] [--out DIR] [--timeout-minutes N]
#   --skip-backends    ComputeBackend names never measured (for a backend that aborts the process on this device)
#   --apk              directory holding kggml-benchmark-app-debug.apk and kggml-benchmark-app-debug-androidTest.apk
#                      (searched recursively; default kggml-benchmark-app/build/outputs/apk), built with
#                      ./gradlew -Pkggml.bundleNative=true :kggml-benchmark-app:assembleDebug \
#                        :kggml-benchmark-app:assembleDebugAndroidTest
#   --timeout-minutes  stop the run after N minutes (default 90); the partial reports stay in device.log
# Device: the connected one (ANDROID_SERIAL=<serial> picks one of several). With none connected, KGGML_AVD=<avd> boots
# that AVD headless, or KGGML_BENCH_CREATE_AVD=1 installs a system image and creates one first (x86_64 google_apis, API
# ${KGGML_BENCH_API:-35}; needs KVM); the emulator is shut down at the end.
# Output (default build/benchmark-android): device.log, instrument.txt, reports/*.json, summary.md (also appended to
# $GITHUB_STEP_SUMMARY when set).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

suite="smoke"
models=""
skip_backends=""
apk_dir="kggml-benchmark-app/build/outputs/apk"
out="${REPO_ROOT}/build/benchmark-android"
timeout_minutes=90
while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite)
      suite="${2:?--suite needs a value}"
      shift
      ;;
    --models)
      models="${2?--models needs a value (may be empty)}"
      shift
      ;;
    --skip-backends)
      skip_backends="${2?--skip-backends needs a value (may be empty)}"
      shift
      ;;
    --apk)
      apk_dir="${2:?--apk needs a value}"
      shift
      ;;
    --out)
      out="${2:?--out needs a value}"
      shift
      ;;
    --timeout-minutes)
      timeout_minutes="${2-}" # validated below (a missing value is a usage error: exit 2)
      [[ $# -ge 2 ]] && shift
      ;;
    -h | --help)
      sed -n '2,21p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done
# A positive decimal number of minutes (leading zeros allowed: 08 is 8, not an invalid octal number).
if [[ ! "${timeout_minutes}" =~ ^[0-9]+$ ]] || ((10#${timeout_minutes} == 0)); then
  echo "--timeout-minutes needs a positive whole number of minutes, got '${timeout_minutes}'" >&2
  exit 2
fi
timeout_minutes=$((10#${timeout_minutes}))

sdk="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "${sdk}" && -f local.properties ]]; then sdk="$(sed -n 's/^sdk\.dir=//p' local.properties | tail -n 1)"; fi
adb=""
if [[ -n "${sdk}" && -x "${sdk}/platform-tools/adb" ]]; then adb="${sdk}/platform-tools/adb"; fi
if [[ -z "${adb}" ]]; then adb="$(command -v adb || true)"; fi
[[ -n "${adb}" && -x "${adb}" ]] || {
  echo "adb not found (install platform-tools or set ANDROID_HOME)" >&2
  exit 2
}
app_apk="$(find "${apk_dir}" -name 'kggml-benchmark-app-debug.apk' 2>/dev/null | head -n 1)"
test_apk="$(find "${apk_dir}" -name 'kggml-benchmark-app-debug-androidTest.apk' 2>/dev/null | head -n 1)"
[[ -f "${app_apk}" && -f "${test_apk}" ]] || {
  echo "APKs not found under ${apk_dir} (build them first, see --help)" >&2
  exit 2
}

booted_pid=""
logcat_pid=""
# shellcheck disable=SC2329 # invoked by the EXIT trap below
cleanup() {
  if [[ -n "${logcat_pid}" ]]; then kill "${logcat_pid}" 2>/dev/null || true; fi
  logcat_pid=""
  if [[ -n "${booted_pid}" ]]; then
    "${adb}" emu kill >/dev/null 2>&1 || true
    wait "${booted_pid}" 2>/dev/null || true
  fi
  booted_pid=""
}
trap cleanup EXIT

if [[ "$("${adb}" get-state 2>/dev/null || true)" != device ]]; then
  avd="${KGGML_AVD:-}"
  if [[ -z "${avd}" && "${KGGML_BENCH_CREATE_AVD:-0}" == 1 ]]; then
    [[ -n "${sdk}" && -d "${sdk}" ]] || {
      echo "Android SDK not found (set ANDROID_HOME) to create an emulator" >&2
      exit 2
    }
    api="${KGGML_BENCH_API:-35}"
    image="system-images;android-${api};google_apis;x86_64"
    sdkmanager="$(find "${sdk}/cmdline-tools" -path '*/bin/sdkmanager' | sort -V | tail -n 1)"
    avdmanager="$(dirname "${sdkmanager}")/avdmanager"
    echo "Installing ${image} and the emulator…"
    yes | "${sdkmanager}" --licenses >/dev/null || true
    "${sdkmanager}" --install "emulator" "${image}" >/dev/null
    avd="kggml-bench-api${api}"
    echo no | "${avdmanager}" create avd --force -n "${avd}" -k "${image}" -d pixel_6
    # The AVD home differs between machines (ANDROID_AVD_HOME, ANDROID_USER_HOME, ~/.android, ~/.config/.android).
    config=""
    for dir in "${ANDROID_AVD_HOME:-}" "${ANDROID_USER_HOME:+${ANDROID_USER_HOME}/avd}" "${HOME}/.android/avd" \
      "${HOME}/.config/.android/avd"; do
      if [[ -n "${dir}" && -f "${dir}/${avd}.avd/config.ini" ]]; then
        config="${dir}/${avd}.avd/config.ini"
        break
      fi
    done
    [[ -n "${config}" ]] || {
      echo "AVD ${avd} was not created (no config.ini found)" >&2
      exit 1
    }
    # Room for the suite's models and enough RAM for llama + whisper side by side.
    {
      echo "hw.ramSize=4096"
      echo "disk.dataPartition.size=8G"
      echo "hw.cpu.ncore=4"
    } >>"${config}"
    # The emulator only looks in ANDROID_AVD_HOME, $ANDROID_SDK_HOME/avd and ~/.android/avd: point it at the AVD.
    ANDROID_AVD_HOME="$(dirname "$(dirname "${config}")")"
    export ANDROID_AVD_HOME
  fi
  [[ -n "${avd}" ]] || {
    echo "No authorized Android device (adb devices). Connect one, set KGGML_AVD=<avd>, or KGGML_BENCH_CREATE_AVD=1." >&2
    exit 2
  }
  echo "Booting emulator ${avd} (headless)…"
  "${sdk}/emulator/emulator" -avd "${avd}" -no-window -no-audio -no-snapshot -no-boot-anim -gpu swiftshader_indirect &
  booted_pid=$!
  # Never wait open-endedly: give up when the emulator process exits (e.g. an unknown AVD) or after 10 minutes.
  for _ in $(seq 1 120); do
    kill -0 "${booted_pid}" 2>/dev/null || {
      echo "emulator exited before booting" >&2
      booted_pid=""
      exit 1
    }
    [[ "$("${adb}" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" == 1 ]] && break
    sleep 5
  done
  [[ "$("${adb}" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" == 1 ]] || {
    echo "emulator did not boot" >&2
    exit 1
  }
fi
echo "Device: $("${adb}" shell getprop ro.product.model | tr -d '\r') ($("${adb}" shell getprop ro.product.cpu.abi | tr -d '\r'))"

mkdir -p "${out}"
echo "Installing the app and test APKs…"
"${adb}" install -r -g "${app_apk}" >/dev/null
"${adb}" install -r -g "${test_apk}" >/dev/null

# The same `am instrument` call Sauce Labs makes, with .sauce/espresso.yml's testOptions as -e arguments.
instrument=(am instrument -w -r -e class com.donfuldauer.kggml.benchmark.app.AndroidBenchmarkTest
  -e kggml.benchmark.suite "${suite}")
if [[ -n "${models}" ]]; then instrument+=(-e kggml.benchmark.models "${models}"); fi
if [[ -n "${skip_backends}" ]]; then instrument+=(-e kggml.benchmark.skipBackends "${skip_backends}"); fi
instrument+=(com.donfuldauer.kggml.benchmark.app.test/androidx.test.runner.AndroidJUnitRunner)

"${adb}" logcat -c || true
"${adb}" logcat -v threadtime >"${out}/device.log" &
logcat_pid=$!

echo "Running suite ${suite} (limit ${timeout_minutes} min)…"
rc=0
"${adb}" shell "${instrument[@]}" >"${out}/instrument.txt" 2>&1 &
instrument_pid=$!
deadline=$((SECONDS + timeout_minutes * 60))
while kill -0 "${instrument_pid}" 2>/dev/null; do
  if ((SECONDS > deadline)); then
    echo "Time limit reached: stopping the instrumentation (partial reports are in device.log)" >&2
    "${adb}" shell am force-stop com.donfuldauer.kggml.benchmark.app || true
    kill "${instrument_pid}" 2>/dev/null || true
    rc=1
    break
  fi
  sleep 10
done
wait "${instrument_pid}" 2>/dev/null || rc=1
grep -q "OK (1 test)" "${out}/instrument.txt" || rc=1
sleep 2 # let logcat flush the last report lines
if [[ -n "${logcat_pid}" ]]; then kill "${logcat_pid}" 2>/dev/null || true; fi
logcat_pid=""

tail -n 5 "${out}/instrument.txt"
python3 "${REPO_ROOT}/scripts/bench/collect_results.py" --out "${out}/reports" --summary "${out}/summary.md" \
  "${out}/device.log" || rc=1
if [[ -n "${GITHUB_STEP_SUMMARY:-}" && -f "${out}/summary.md" ]]; then cat "${out}/summary.md" >>"${GITHUB_STEP_SUMMARY}"; fi
exit "${rc}"
