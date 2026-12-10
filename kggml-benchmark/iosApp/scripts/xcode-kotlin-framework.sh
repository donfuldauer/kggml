#!/usr/bin/env bash
# "Compile Kotlin framework" build phase of the benchmark host app (kggml-benchmark/iosApp).
# Builds the Apple static libraries of :kggml-runtime / :kggml-whisper / :kggml-llama into build/native-apple when missing
# (scripts/ios/build-apple-static.sh bench), then the static KggmlBenchmark Kotlin framework, which links them, for the
# configuration and SDK Xcode is building.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

# Xcode runs build phases with a minimal environment (no shell profile): locate JDK 17+.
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
# Homebrew's CMake / Ninja for the native builds (Xcode's PATH has neither).
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH}"

cd "${REPO_ROOT}"
./scripts/ios/build-apple-static.sh bench
# In CI (package-ios-xcuitest.sh in device-benchmarks.yml) through the Gradle deprecation gate; local Xcode builds stay
# lenient.
if [[ "${CI:-}" == true ]]; then
  exec ./scripts/ci/gradle-strict.sh --console=plain :kggml-benchmark:embedAndSignAppleFrameworkForXcode
fi
exec ./gradlew --console=plain :kggml-benchmark:embedAndSignAppleFrameworkForXcode
