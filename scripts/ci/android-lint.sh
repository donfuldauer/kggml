#!/usr/bin/env bash
# Android Lint (#204) on every library module of the root build (com.android.lint on the KMP Android library plugin,
# build-logic KggmlKmpLibraryPlugin.kt) and on both standalone sample builds (their shared module and :androidApp).
# Every warning is an error; the only baseline is samples/whisper-only-minimal/androidApp/lint-baseline.xml. `check`
# runs lint too; this script runs just lint, early in the Ubuntu CI job and in ci-local.sh step `android`.
#
# Usage: scripts/ci/android-lint.sh [extra Gradle args...]   (needs the Android SDK: ANDROID_HOME or local.properties)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
strict="${REPO_ROOT}/scripts/ci/gradle-strict.sh"

cd "${REPO_ROOT}"
"${strict}" lint --console=plain "$@"
# The samples' Kggml version, when it is not on Maven Central yet, comes from Maven local.
./scripts/ci/samples-sdk.sh publish --console=plain
for sample in kggml-showcase whisper-only-minimal; do
  (cd "${REPO_ROOT}/samples/${sample}" && "${strict}" lint --console=plain "$@")
done
echo "android-lint: root build and both sample builds pass Android Lint"
