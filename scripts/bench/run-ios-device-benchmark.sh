#!/usr/bin/env bash
# Runs the :kggml-benchmark suite unattended on a connected iPhone (macOS + Xcode 16+) the way Sauce Labs runs it: as
# the XCUITest BenchmarkUITests/test<Suite> of kggml-benchmark/iosApp (`xcodebuild test`, signed with your team). The
# UI test launches the app with the auto-run arguments and waits for it; its output carries the report
# (`KGGML_BENCH_JSON`), and the app's Documents/benchmark-results are copied off the phone as well. The reports are
# summarized with scripts/bench/collect_results.py.
#
# Usage: scripts/bench/run-ios-device-benchmark.sh [--suite smoke|standard|full] [--models id,id] [--skip-backends A,B]
#                                                  [--out DIR] [--timeout-minutes N]
#   --timeout-minutes  stop xcodebuild after N minutes, build included (default 150); the reports written so far are
#                      still copied off the phone and summarized
# Environment:
#   KGGML_IOS_TEAM       Apple development team id. Default: the OU of the first "Apple Development" signing
#                        certificate in the keychain (what Xcode created when the Apple ID was added to Xcode).
#   KGGML_IOS_BUNDLE_ID  app bundle identifier (the UI test runner gets `<id>.uitests`). Default
#                        com.donfuldauer.kggml.benchmark.app; when signing rejects it (identifiers are unique across
#                        Apple developer accounts), the build is retried once with com.donfuldauer.kggml.benchmark.<team>.
#   KGGML_IOS_DEVICE     device identifier from `xcrun devicectl list devices` (default: the first connected iPhone).
# Output (default build/benchmark-ios-device): test.log, result.xcresult, reports/*.json, summary.md.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

suite="smoke"
models=""
skip_backends=""
out="${REPO_ROOT}/build/benchmark-ios-device"
timeout_minutes=150
while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite)
      suite="${2:?--suite needs a value}"
      shift
      ;;
    --models)
      [[ $# -ge 2 ]] || {
        echo "--models needs a value (may be empty)" >&2
        exit 2
      }
      models="$2"
      shift
      ;;
    --skip-backends)
      skip_backends="${2:?--skip-backends needs a value}"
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
      sed -n '2,19p' "$0"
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

[[ "$(uname -s)" == Darwin ]] || {
  echo "run-ios-device-benchmark.sh needs a macOS host with Xcode" >&2
  exit 2
}
team="${KGGML_IOS_TEAM:-}"
if [[ -z "${team}" ]]; then
  # The team id is the OU of the Apple Development certificate Xcode created for the signed-in Apple ID.
  team="$(security find-certificate -a -c "Apple Development" -p 2>/dev/null \
    | openssl x509 -noout -subject 2>/dev/null | sed -n 's/.*OU *= *\([A-Z0-9]\{10\}\).*/\1/p' | head -n 1)"
fi
[[ -n "${team}" ]] || {
  echo "No Apple Development certificate found: add an Apple ID in Xcode (Settings → Accounts) or set KGGML_IOS_TEAM" >&2
  exit 2
}
bundle="${KGGML_IOS_BUNDLE_ID:-com.donfuldauer.kggml.benchmark.app}"
mkdir -p "${out}/reports"

device="${KGGML_IOS_DEVICE:-}"
if [[ -z "${device}" ]]; then
  xcrun devicectl list devices --json-output "${out}/devices.json" >/dev/null
  device="$(python3 -c '
import json, sys
devices = json.load(open(sys.argv[1]))["result"]["devices"]
for d in devices:
    props = d.get("hardwareProperties", {})
    state = d.get("connectionProperties", {}).get("tunnelState")
    if props.get("platform") == "iOS" and props.get("deviceType") == "iPhone" and state != "unavailable":
        print(d["identifier"])
        break
' "${out}/devices.json")"
fi
[[ -n "${device}" ]] || {
  echo "No connected iPhone found (xcrun devicectl list devices); set KGGML_IOS_DEVICE" >&2
  exit 2
}
echo "iPhone: ${device}"

case "${suite}" in
  smoke) test_name=testSmoke ;;
  standard) test_name=testStandard ;;
  full) test_name=testFull ;;
  *)
    echo "unknown suite ${suite}" >&2
    exit 2
    ;;
esac
rm -rf "${out}/result.xcresult" "${out}/reports"
mkdir -p "${out}/reports"
# Reports the app wrote before this point are earlier runs' (Documents/benchmark-results keeps them all).
run_started_ms="$(python3 -c 'import time; print(int(time.time() * 1000))')"

run_tests() {
  echo "Running BenchmarkUITests/${test_name} on the iPhone (team ${team}, bundle ${bundle})…"
  echo "(the first run also builds the Apple static libraries and the Kotlin framework: about 30 minutes)"
  # TEST_RUNNER_<name> variables reach the UI test runner as <name> (BenchmarkUITests passes them to the app).
  TEST_RUNNER_KGGML_SKIP_BACKENDS="${skip_backends}" TEST_RUNNER_KGGML_MODELS="${models}" \
    xcodebuild test -project kggml-benchmark/iosApp/iosApp.xcodeproj -scheme iosApp -configuration Release \
    -destination "id=${device}" -derivedDataPath build/ios-apps/kggml-benchmark-device \
    -resultBundlePath "${out}/result.xcresult" -only-testing:"KggmlBenchmarkUITests/BenchmarkUITests/${test_name}" \
    -allowProvisioningUpdates -allowProvisioningDeviceRegistration DEVELOPMENT_TEAM="${team}" \
    KGGML_BUNDLE_ID="${bundle}" CODE_SIGN_STYLE=Automatic >"${out}/test.log" 2>&1 &
  local pid=$!
  # Never wait open-endedly: signing, device preparation or a locked phone ("Unlock … to Continue") can stall before
  # the UI test's own time limit applies. macOS has no `timeout`, so a watchdog loop stops xcodebuild at the deadline
  # (one deadline for the whole run, retry included).
  while kill -0 "${pid}" 2>/dev/null; do
    if ((SECONDS > deadline)); then
      echo "Time limit (${timeout_minutes} min) reached: stopping xcodebuild (log: ${out}/test.log)" >&2
      kill "${pid}" 2>/dev/null || true
      sleep 5
      kill -9 "${pid}" 2>/dev/null || true
      wait "${pid}" 2>/dev/null || true
      return 1
    fi
    sleep 10
  done
  wait "${pid}"
}
rc=0
deadline=$((SECONDS + timeout_minutes * 60))
if ! run_tests; then
  if ((SECONDS < deadline)) && [[ -z "${KGGML_IOS_BUNDLE_ID:-}" ]] && grep -qiE "bundle identifier|not available|cannot be registered" "${out}/test.log"; then
    bundle="com.donfuldauer.kggml.benchmark.$(printf '%s' "${team}" | tr '[:upper:]' '[:lower:]')"
    echo "The default bundle identifier was rejected; retrying with ${bundle}"
    rm -rf "${out}/result.xcresult"
    run_tests || rc=1
  else
    rc=1
  fi
fi
if [[ "${rc}" != 0 ]]; then
  grep -E "error:|failed|Test Case .* failed|KGGML_BENCH_PROGRESS" "${out}/test.log" | tail -n 30 >&2 || true
  echo "xcodebuild test failed (full log: ${out}/test.log)" >&2
fi

echo "Copying this run's reports off the phone…"
xcrun devicectl device copy from --device "${device}" --domain-type appDataContainer --domain-identifier "${bundle}" \
  --source Documents/benchmark-results --destination "${out}/reports" || echo "(no reports copied; using test.log)"

# Keep only the reports this run wrote: the app's Documents folder accumulates every earlier run's.
python3 - "${out}/reports" "${run_started_ms}" <<'PY'
import json, pathlib, sys
folder, started = pathlib.Path(sys.argv[1]), int(sys.argv[2])
for path in folder.rglob("*.json"):
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        continue
    if isinstance(report, dict) and "runId" in report and int(report.get("startedAt", 0)) < started:
        path.unlink()
PY

python3 "${REPO_ROOT}/scripts/bench/collect_results.py" --out "${out}/reports" --summary "${out}/summary.md" \
  "${out}/reports" "${out}/test.log" || rc=1
exit "${rc}"
