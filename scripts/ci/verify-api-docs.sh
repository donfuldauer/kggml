#!/usr/bin/env bash
# API reference audit (issue #153). Builds the Dokka site (`./gradlew dokkaGenerate`: every published library
# module's own site plus the aggregated one at build/dokka/html) with every Dokka task re-run (-Pkggml.dokkaVerify=true),
# then fails if Dokka reported an undocumented public declaration (AGENTS.md rule 7) or the aggregated site misses a
# published module. Gradle runs through scripts/ci/gradle-strict.sh (issue #152: an unlisted Gradle deprecation fails).
# Called by scripts/ci/stage-release.sh, i.e. by release.yml, the release dry-run of ci.yml and
# ./scripts/ci-local.sh.
#
# Usage: scripts/ci/verify-api-docs.sh [<gradle args>...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

MODULES=(
  kggml-core-api kggml-runtime kggml-runtime-vulkan kggml-runtime-opencl
  kggml-whisper kggml-llama kggml-llama-multimodal kggml-llama-agent kggml-diffusion
  kggml-diffusion-tokenizer-t5 kggml-diffusion-tokenizer-umt5 kggml-diffusion-tokenizer-qwen
  kggml-diffusion-tokenizer-mistral kggml-upscaler kggml-transcribe kggml-transcribe-fastconformer kggml-model-manager kggml-audio
)

console_args=(--console=plain)
for arg in "$@"; do
  [[ "${arg}" == --console || "${arg}" == --console=* ]] && console_args=()
done

log="$(mktemp)"
trap 'rm -f "${log}"' EXIT
echo "==> Building the API reference (Dokka)"
set +e
"${REPO_ROOT}/scripts/ci/gradle-strict.sh" dokkaGenerate -Pkggml.dokkaVerify=true ${console_args[@]+"${console_args[@]}"} "$@" 2>&1 | tee "${log}"
status=${PIPESTATUS[0]}
set -e
[[ ${status} -eq 0 ]] || {
  echo "FAIL: dokkaGenerate (gradle-strict.sh) exited with ${status}" >&2
  exit "${status}"
}

errors=0
undocumented="$(grep -F '] Undocumented: ' "${log}" | sed 's/^.*] Undocumented: //' | LC_ALL=C sort -u || true)"
if [[ -n "${undocumented}" ]]; then
  echo "FAIL: public declarations without KDoc (AGENTS.md rule 7):" >&2
  printf '  %s\n' "${undocumented}" >&2
  errors=$((errors + 1))
fi
for module in "${MODULES[@]}"; do
  [[ -f "build/dokka/html/${module}/index.html" ]] || {
    echo "FAIL: the aggregated API reference has no ${module} (build/dokka/html/${module}/index.html)" >&2
    errors=$((errors + 1))
  }
  [[ -f "${module}/Module.md" ]] || {
    echo "FAIL: ${module}/Module.md (the module's overview page) is missing" >&2
    errors=$((errors + 1))
  }
done
[[ ${errors} -eq 0 ]] || exit 1
echo "API reference: build/dokka/html (${#MODULES[@]} modules, no undocumented public declarations)"
