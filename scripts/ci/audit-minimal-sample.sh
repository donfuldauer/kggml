#!/usr/bin/env bash
# One-off binary symbol leakage audit of the standalone `whisper-only-minimal` sample (AGENTS.md §2.1) on its
# shipped artifacts, via scripts/audit-binary-symbols.sh. Intended for manual / local one-off runs rather than CI.
#
#   android   Self-tests the audit script, assembles the release APK (consuming published Kggml Android AARs from
#             Maven Central) and audits every ABI in it.
#   desktop   Audits the JVM desktop app: its jar plus resolved runtime classpath (no llama / diffusion / GPU add-on
#             classes or native libraries; whisper present).
#   ios       (macOS) Audits WhisperOnlyMinimal.framework (debug, iosArm64 + iosSimulatorArm64; link them first
#             with `(cd samples/whisper-only-minimal && ./gradlew linkDebugFrameworkIos*)`) together with the
#             matching slices of the downloaded GgmlRuntime.xcframework and KggmlWhisper.xcframework.
#
# Extra arguments are passed to Gradle (android / desktop modes).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
AUDIT="${REPO_ROOT}/scripts/audit-binary-symbols.sh"
SAMPLE_DIR="${REPO_ROOT}/samples/whisper-only-minimal"

mode="${1:-}"
shift || true
# The sample's Kggml version, while it is the release in preparation, comes from Maven local: published here with
# the Android native libraries packaged for the APK audit (a release bundles them too), without them for desktop.
case "${mode}" in
  android) ./scripts/ci/samples-sdk.sh publish --console=plain -Pkggml.bundleNative=true ;;
  desktop) ./scripts/ci/samples-sdk.sh publish --console=plain ;;
esac
case "${mode}" in
  android)
    ./scripts/tests/test-audit-binary-symbols.sh
    (cd "${SAMPLE_DIR}" && ./gradlew :androidApp:assembleRelease --console=plain "$@")
    "${AUDIT}" apk "${SAMPLE_DIR}/androidApp/build/outputs/apk/release/androidApp-release-unsigned.apk"
    ;;
  desktop)
    # --console=plain unless the caller passed its own (Gradle rejects a repeated --console).
    gradle_args=("$@")
    [[ " $* " == *" --console"* ]] || gradle_args+=(--console=plain)
    (cd "${SAMPLE_DIR}" && ./gradlew desktopDistribution "${gradle_args[@]}")
    "${AUDIT}" jars "${SAMPLE_DIR}/build/desktop-dist/lib"
    ;;
  ios)
    xcf="${SAMPLE_DIR}/build/kggml-xcframeworks"
    for pair in iosArm64:ios-arm64 iosSimulatorArm64:ios-arm64-simulator; do
      target="${pair%%:*}" slice="${pair##*:}"
      echo "==> ${target} (${slice})"
      "${AUDIT}" ios \
        "${SAMPLE_DIR}/build/bin/${target}/debugFramework/WhisperOnlyMinimal.framework" \
        "${xcf}/GgmlRuntime.xcframework/${slice}/GgmlRuntime.framework" \
        "${xcf}/KggmlWhisper.xcframework/${slice}/KggmlWhisper.framework"
    done
    ;;
  *)
    echo "usage: $0 android [gradle args...] | desktop [gradle args...] | ios" >&2
    exit 2
    ;;
esac
