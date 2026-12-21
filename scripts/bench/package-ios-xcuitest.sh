#!/usr/bin/env bash
# Builds the iOS benchmark host app and its XCUITest runner for real devices (`xcodebuild build-for-testing`) and
# packages both as the .ipa files Sauce Labs XCUITest takes (`.sauce/xcuitest.yml`): Payload/<name>.app, zipped.
# macOS only. With KGGML_IOS_TEAM set (and an Apple ID in Xcode) both are signed with that team; without it they are
# built unsigned (CI checks that the app and the UI test compile and link; Sauce Labs re-signs uploaded apps for its
# public devices).
#
# Usage: scripts/bench/package-ios-xcuitest.sh [--out DIR]
#   KGGML_IOS_TEAM / KGGML_IOS_BUNDLE_ID as in run-ios-device-benchmark.sh.
# Output (default build/ios-xcuitest): KggmlBenchmarkApp.ipa, KggmlBenchmarkUITests-Runner.ipa, build.log.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

out="${REPO_ROOT}/build/ios-xcuitest"
if [[ "${1:-}" == --out ]]; then out="${2:?--out needs a value}"; fi
[[ "$(uname -s)" == Darwin ]] || {
  echo "package-ios-xcuitest.sh needs a macOS host with Xcode" >&2
  exit 2
}
mkdir -p "${out}"
out="$(cd "${out}" && pwd)" # absolute: zip runs from a staging directory
derived="build/ios-apps/kggml-benchmark-xcuitest"

signing=(CODE_SIGNING_ALLOWED=NO)
if [[ -n "${KGGML_IOS_TEAM:-}" ]]; then
  signing=(-allowProvisioningUpdates DEVELOPMENT_TEAM="${KGGML_IOS_TEAM}" CODE_SIGN_STYLE=Automatic)
fi
if [[ -n "${KGGML_IOS_BUNDLE_ID:-}" ]]; then signing+=(KGGML_BUNDLE_ID="${KGGML_IOS_BUNDLE_ID}"); fi

echo "Building the app and the XCUITest runner for devices (Release)…"
xcodebuild build-for-testing -project kggml-benchmark/iosApp/iosApp.xcodeproj -scheme iosApp \
  -configuration Release -destination "generic/platform=iOS" -derivedDataPath "${derived}" "${signing[@]}" \
  >"${out}/build.log" 2>&1 || {
    grep -E "error:" "${out}/build.log" | head -n 30 >&2 || tail -n 40 "${out}/build.log" >&2
    echo "xcodebuild build-for-testing failed (full log: ${out}/build.log)" >&2
    exit 1
  }

products="${derived}/Build/Products/Release-iphoneos"
for app in KggmlBenchmarkApp KggmlBenchmarkUITests-Runner; do
  [[ -d "${products}/${app}.app" ]] || {
    echo "missing ${products}/${app}.app" >&2
    exit 1
  }
  staging="$(mktemp -d)"
  mkdir -p "${staging}/Payload"
  cp -R "${products}/${app}.app" "${staging}/Payload/"
  rm -f "${out}/${app}.ipa"
  (cd "${staging}" && zip -qry "${out}/${app}.ipa" Payload)
  rm -rf "${staging}"
  echo "Packaged ${out}/${app}.ipa"
done
