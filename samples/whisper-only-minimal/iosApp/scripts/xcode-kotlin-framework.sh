#!/usr/bin/env bash
# "Compile Kotlin framework" build phase of the standalone whisper-only-minimal Xcode host app.
# Downloads the published Kggml runtime and whisper XCFrameworks if missing and builds the static Kotlin framework.
set -euo pipefail

SAMPLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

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

cd "${SAMPLE_ROOT}"
exec ./gradlew --console=plain fetchKggmlXcframeworks embedAndSignAppleFrameworkForXcode
