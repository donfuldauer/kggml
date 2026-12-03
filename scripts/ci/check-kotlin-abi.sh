#!/usr/bin/env bash
# Kotlin public ABI check of every published SDK module (issue #150), against the committed `kggml-*/api/` dumps
# (KGP ABI validation, enabled for every module by the `kggml.kmp.library` convention plugin; `@InternalKggmlApi`
# declarations are excluded).
#
# `./gradlew check` already runs checkKotlinAbi. On Linux / Windows hosts the Apple klib dumps cannot be built and are
# taken from the committed dump, so the macOS CI job runs this script for the complete check. When the check fails,
# the script regenerates the dumps (updateKotlinAbi) and copies every module's api/ directory to
# build/kotlin-abi-dumps/<module>/api, which CI uploads as the `kotlin-abi-dumps` artifact: a PR made without a macOS
# host can download it and commit the complete dumps. The script still fails in that case.
#
# Usage: scripts/ci/check-kotlin-abi.sh [--update] [-- <extra Gradle args>]
#   --update  write the dumps (updateKotlinAbi) instead of checking them; on macOS the klib dumps are complete
# Shared by CI (.github/workflows/ci.yml, macOS job) and contributors (docs/RELEASING.md, "API compatibility").
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
update=false
gradle_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --update) update=true ;;
    --)
      shift
      gradle_args=("$@")
      break
      ;;
    -h | --help)
      sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

# Plain console unless the caller passes its own --console (Gradle rejects the option twice).
[[ " ${gradle_args[*]-} " == *" --console="* ]] || gradle_args+=(--console=plain)

if [[ "${update}" == true ]]; then
  ./gradlew updateKotlinAbi ${gradle_args[@]+"${gradle_args[@]}"}
  [[ "$(uname -s)" == "Darwin" ]] || echo "note: not a macOS host; the Apple klib dumps keep their committed content" >&2
  exit 0
fi

# Through the CI deprecation gate (scripts/ci/gradle-strict.sh, issue #152), like every other CI Gradle run.
if ./scripts/ci/gradle-strict.sh checkKotlinAbi --continue ${gradle_args[@]+"${gradle_args[@]}"}; then
  echo "Kotlin ABI dumps: OK"
  exit 0
fi

echo "Kotlin ABI check failed; regenerating the dumps for the kotlin-abi-dumps artifact" >&2
out="${REPO_ROOT}/build/kotlin-abi-dumps"
rm -rf "${out}"
if ./gradlew updateKotlinAbi --continue ${gradle_args[@]+"${gradle_args[@]}"}; then
  for api in kggml-*/api; do
    [[ -d "${api}" ]] || continue
    mkdir -p "${out}/$(dirname "${api}")"
    cp -R "${api}" "${out}/$(dirname "${api}")/"
  done
  git --no-pager diff --stat -- 'kggml-*/api' >&2 || true
  echo "Regenerated dumps: ${out} (commit them if the API change is intended; docs/RELEASING.md)" >&2
fi
exit 1
