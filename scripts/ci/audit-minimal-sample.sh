#!/usr/bin/env bash
# One-off binary symbol leakage audit of the standalone `whisper-only-minimal` sample (AGENTS.md §2.1) on its
# shipped artifacts, via scripts/audit-binary-symbols.sh. Intended for manual / local one-off runs rather than CI.
#
#   android   Self-tests the audit script, assembles the release APK against this checkout (an included build,
#             -Pkggml.sdk=checkout, with the Android native libraries built and packaged as a release AAR has them)
#             and audits every ABI in it.
#   desktop   Audits the JVM desktop app: its jar plus resolved runtime classpath (no llama / diffusion / GPU add-on
#             classes or native libraries; whisper present).
#   ios       (macOS) Audits the linked Kotlin framework WhisperOnlyMinimal.framework (debug, iosArm64 and
#             iosSimulatorArm64; link them first with
#             `(cd samples/whisper-only-minimal && ./gradlew linkDebugFrameworkIosArm64 linkDebugFrameworkIosSimulatorArm64)`),
#             which holds the static Kggml libraries of the klibs (issue #285): one ggml, the whisper engine, and no
#             llama / libmtmd / stable-diffusion symbol.
#   macos     (macOS) Audits the Kotlin/Native macOS command-line executable (issue #372; link it first with
#             `(cd samples/whisper-only-minimal && ./gradlew linkReleaseExecutableMacosArm64)`): the same symbol audit,
#             plus exactly one ggml (scripts/ci/audit-apple-single-ggml.sh).
#
# Extra arguments are passed to Gradle (android / desktop modes).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
AUDIT="${REPO_ROOT}/scripts/audit-binary-symbols.sh"
SAMPLE_DIR="${REPO_ROOT}/samples/whisper-only-minimal"

mode="${1:-}"
shift || true
case "${mode}" in
  android)
    ./scripts/tests/test-audit-binary-symbols.sh
    (cd "${SAMPLE_DIR}" && ./gradlew :androidApp:assembleRelease -Pkggml.sdk=checkout -Pkggml.bundleNative=true --console=plain "$@")
    "${AUDIT}" apk "${SAMPLE_DIR}/androidApp/build/outputs/apk/release/androidApp-release-unsigned.apk"
    ;;
  desktop)
    # --console=plain unless the caller passed its own (Gradle rejects a repeated --console).
    gradle_args=("$@")
    [[ " $* " == *" --console"* ]] || gradle_args+=(--console=plain)
    (cd "${SAMPLE_DIR}" && ./gradlew desktopDistribution -Pkggml.sdk=checkout "${gradle_args[@]}")
    "${AUDIT}" jars "${SAMPLE_DIR}/build/desktop-dist/lib"
    ;;
  ios)
    for target in iosArm64 iosSimulatorArm64; do
      echo "==> ${target}"
      "${AUDIT}" ios "${SAMPLE_DIR}/build/bin/${target}/debugFramework/WhisperOnlyMinimal.framework"
    done
    ;;
  macos)
    executable="${SAMPLE_DIR}/build/bin/macosArm64/releaseExecutable/whisper-only-minimal.kexe"
    "${AUDIT}" ios "${executable}"
    "${REPO_ROOT}/scripts/ci/audit-apple-single-ggml.sh" "${executable}"
    ;;
  *)
    echo "usage: $0 android [gradle args...] | desktop [gradle args...] | ios | macos" >&2
    exit 2
    ;;
esac
