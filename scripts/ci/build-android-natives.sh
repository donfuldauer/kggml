#!/usr/bin/env bash
# Cross-compiles the Android native libraries a change needs with the NDK and audits their linkage: ci.yml's Ubuntu
# job and ./scripts/ci-local.sh (step android).
#
# The runtime (ggml) is always built, since every other library links it (ccache makes an unchanged runtime cheap).
# The engines and the GPU add-ons are built when named, or all of them with "all" (the default): a pull request that
# changes only llama's native code builds the runtime and llama, not whisper, diffusion, Vulkan and OpenCL
# (scripts/ci/classify_changes.py output native_modules; docs/CI_WORKFLOWS.md, "Module scoping").
#
# Usage: scripts/ci/build-android-natives.sh [all | <module> ...]
#   module: runtime whisper llama diffusion upscaler transcribe vulkan opencl
# Finally the native size report (scripts/ci/native-size-report.sh, issue #450) checks every Android library built so
# far against its budget in scripts/ci/native-size-budget.txt.
# Environment: ANDROID_NDK_HOME (or what the build-android.sh scripts find), KGGML_ANDROID_ABIS (default
# "arm64-v8a x86_64"), KGGML_DRY_RUN=1 prints the commands instead of running them.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
read -r -a abis <<<"${KGGML_ANDROID_ABIS:-arm64-v8a x86_64}"
all_modules=(whisper llama diffusion upscaler transcribe vulkan opencl)

requested=("$@")
[[ ${#requested[@]} -gt 0 ]] || requested=(all)
# One argument may carry the whole space-separated list (a workflow output).
read -r -a requested <<<"${requested[*]}"

selected=()
for module in "${requested[@]}"; do
  case "${module}" in
    all | runtime)
      selected=("${all_modules[@]}")
      break
      ;;
    whisper | llama | diffusion | upscaler | transcribe | vulkan | opencl) selected+=("${module}") ;;
    -h | --help)
      sed -n '2,16p' "$0"
      exit 0
      ;;
    *)
      echo "build-android-natives: unknown module '${module}' (runtime whisper llama diffusion upscaler transcribe vulkan opencl all)" >&2
      exit 2
      ;;
  esac
done

run() {
  if [[ "${KGGML_DRY_RUN:-0}" == "1" ]]; then
    echo "$*"
  else
    "$@"
  fi
}

has() {
  local module
  for module in "${selected[@]+"${selected[@]}"}"; do
    [[ "${module}" == "$1" ]] && return 0
  done
  return 1
}

echo "build-android-natives: runtime ${selected[*]+${selected[*]}} (${abis[*]})"
run "${REPO_ROOT}/kggml-runtime/native/scripts/build-android.sh" "${abis[@]}"
run "${REPO_ROOT}/scripts/ci/audit-android-linkage.sh" "${abis[@]}"
for engine in whisper llama diffusion upscaler transcribe; do
  if has "${engine}"; then
    run "${REPO_ROOT}/kggml-${engine}/native/scripts/build-android.sh" "${abis[@]}"
    run "${REPO_ROOT}/scripts/ci/audit-${engine}-linkage.sh" android "${abis[@]}"
  fi
done
# The GPU add-ons: ggml's Vulkan and OpenCL backend modules against the runtime's ggml.
for addon in vulkan opencl; do
  if has "${addon}"; then
    run "${REPO_ROOT}/kggml-runtime-${addon}/native/scripts/build-android.sh" "${abis[@]}"
    run "${REPO_ROOT}/scripts/ci/audit-gpu-addon.sh" "${addon}" "${abis[@]}"
  fi
done
# Stripped size of every Android library against its budget (issue #450; libraries a scoped build skipped: "not built").
size_args=()
for abi in "${abis[@]}"; do
  size_args+=(--platform "android-${abi}" --require "android-${abi}")
done
run "${REPO_ROOT}/scripts/ci/native-size-report.sh" "${size_args[@]}"
