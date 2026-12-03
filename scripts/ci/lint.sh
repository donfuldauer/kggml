#!/usr/bin/env bash
# Kotlin lint gate (issue #141): ktlint formatting through Spotless (rules in .editorconfig) and Detekt static analysis
# (config/detekt/detekt.yml + each module's detekt-baseline.xml). Both are also part of `./gradlew check`; this runs
# just these two, so formatting and new Detekt findings fail fast, before any native build.
#
# Fix formatting with `./gradlew spotlessApply`. After editing .editorconfig, run `./gradlew --stop` first: ktlint
# caches the parsed .editorconfig inside the Gradle daemon.
#
# Called by .github/workflows/ci.yml (Ubuntu job) and ./scripts/ci-local.sh (step `lint`).
# Usage: scripts/ci/lint.sh [extra Gradle arguments]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec "$(dirname "${BASH_SOURCE[0]}")/gradle-strict.sh" spotlessCheck detekt detektMainJvm buildHealth --console=plain "$@"
