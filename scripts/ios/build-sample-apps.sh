#!/usr/bin/env bash
# Builds the samples' Xcode host apps (samples/kggml-showcase/iosApp, samples/whisper-only-minimal/iosApp) with
# xcodebuild, unsigned: for the simulator, for devices (generic iOS, arm64), or both. Each standalone sample builds
# against this checkout (KGGML_SDK=checkout, the default; KGGML_SDK=central uses Maven Central) and builds its static
# Kotlin framework, which carries Kggml's native code (the klibs' Apple static libraries, issue #285), during the Xcode
# build phase. In checkout mode the checkout's Apple static libraries are built first when missing
# (scripts/ios/build-apple-static.sh). Products land in build/ios-apps/<sample>/Build/Products.
# Used by CI (macOS job, samples-at-tag.yml) and locally (macOS only).
#
# Usage: scripts/ios/build-sample-apps.sh [simulator|device|all] [sample...]
#   sample: kggml-showcase, whisper-only-minimal (default: both)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
kind="${1:-all}"
case "${kind}" in simulator | device | all) ;; *)
  echo "usage: $0 [simulator|device|all] [sample...]" >&2
  exit 2
  ;;
esac
shift $(($# > 0 ? 1 : 0))
samples=("$@")
((${#samples[@]})) || samples=(kggml-showcase whisper-only-minimal)

destinations=()
[[ "${kind}" != device ]] && destinations+=("generic/platform=iOS Simulator")
[[ "${kind}" != simulator ]] && destinations+=("generic/platform=iOS")

# Locate JDK 17+ before running Gradle when JAVA_HOME is unset and Homebrew JDK is not symlinked system-wide.
if [[ -z "${JAVA_HOME:-}" || ! -x "${JAVA_HOME}/bin/java" ]]; then
  for candidate in \
    "$(/usr/libexec/java_home -v 17 2>/dev/null || true)" \
    "$(/usr/libexec/java_home -v 21 2>/dev/null || true)" \
    "$(/usr/libexec/java_home 2>/dev/null || true)" \
    /opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home \
    /usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home; do
    if [[ -n "${candidate}" && -x "${candidate}/bin/java" ]]; then
      export JAVA_HOME="${candidate}"
      break
    fi
  done
fi
[[ -x "${JAVA_HOME:-}/bin/java" ]] || {
  echo "error: JDK 17+ not found: set JAVA_HOME (e.g. brew install openjdk@17)" >&2
  exit 1
}

# The samples build against this checkout (an included build; explicit, a release commit would default to Maven
# Central) unless the caller chose KGGML_SDK=central. The variable reaches the Xcode build phase's Gradle call too.
export KGGML_SDK="${KGGML_SDK:-checkout}"
if [[ "${KGGML_SDK}" == checkout ]]; then
  apple_set=all
  [[ "${samples[*]}" == whisper-only-minimal ]] && apple_set=whisper
  ./scripts/ios/build-apple-static.sh "${apple_set}"
fi

for sample in "${samples[@]}"; do
  project="samples/${sample}/iosApp/iosApp.xcodeproj"
  [[ -d "${project}" ]] || {
    echo "no Xcode project at ${project}" >&2
    exit 2
  }
  for destination in "${destinations[@]}"; do
    echo "==== ${sample}: ${destination} ===="
    xcodebuild -project "${project}" -scheme iosApp -configuration Debug -destination "${destination}" \
      -derivedDataPath "build/ios-apps/${sample}" CODE_SIGNING_ALLOWED=NO build -quiet
  done
done
echo "iOS sample apps built (${kind}): ${samples[*]}"
