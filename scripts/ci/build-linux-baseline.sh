#!/usr/bin/env bash
# Builds the Linux desktop natives that ship in the JVM jars inside the pinned glibc-baseline container
# (scripts/ci/linux-baseline/Dockerfile: Ubuntu 22.04, glibc 2.35; issue #329), so what the jars need from the system
# does not follow the image of the build runner, then audits them with scripts/ci/audit-glibc-baseline.sh.
#
# Output (the same places as the host builds, so Gradle stages them with `-x :kggml-runtime:buildNativeHostRelease`
# and `-x :kggml-<engine>:buildNativeHostRelease`):
#   build/native-release-install   the release runtime (:kggml-runtime:stageJvmNativeResources) and, with --engines,
#                                  the release libraries of the three engines (and llama's multimodal add-on) linked against it
#                                  (:kggml-<engine>:stageJvmNativeResources; issue #389)
#   build/native-vulkan-jvm        with --vulkan: the desktop Vulkan add-on module (linux-x86_64 only, #92)
# The container's CMake trees never share a directory with a host build, whose configure would otherwise reuse the
# container's compilers: the runtime is configured in build/native-release-baseline, each engine in
# build/native-<engine>-release-baseline, and the add-on's preset tree
# (build/native-vulkan-linux-x64) is removed again when the script exits, after the add-on audit
# (scripts/ci/audit-gpu-addon.sh vulkan --desktop linux-x86_64) has run here.
#
# Usage: scripts/ci/build-linux-baseline.sh <linux-x86_64|linux-aarch64> [--vulkan] [--engines]
#   Needs Docker on an x86_64 Linux host (hosted ubuntu-* runners have it). The container runs as the calling user on
#   the checkout mounted at its own path. --engines also builds whisper, llama, diffusion, upscaler and transcribe
#   (desktop-natives.yml).
#   KGGML_LINUX_BASELINE_IMAGE=<image> uses an image built beforehand instead of building the Dockerfile.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE_DIR="${REPO_ROOT}/scripts/ci/linux-baseline"

platform=""
vulkan=0
engines=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    linux-x86_64 | linux-aarch64) platform="$1" ;;
    --vulkan) vulkan=1 ;;
    --engines) engines=1 ;;
    -h | --help)
      sed -n '2,22p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done
[[ -n "${platform}" ]] || {
  echo "usage: $0 <linux-x86_64|linux-aarch64> [--vulkan] [--engines]" >&2
  exit 2
}
[[ ${vulkan} -eq 0 || "${platform}" == linux-x86_64 ]] || {
  echo "--vulkan: the desktop Vulkan add-on is built for linux-x86_64 only" >&2
  exit 2
}
[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || {
  echo "the baseline container is x86_64 Linux: run this on an x86_64 Linux host" >&2
  exit 1
}
command -v docker >/dev/null 2>&1 || {
  echo "docker not found: the glibc-baseline build runs in a container" >&2
  exit 1
}

image="${KGGML_LINUX_BASELINE_IMAGE:-}"
if [[ -z "${image}" ]]; then
  image="kggml-linux-baseline:local"
  echo "==> building the baseline image (${IMAGE_DIR}/Dockerfile)"
  docker build --quiet --tag "${image}" "${IMAGE_DIR}"
fi

mounts=(--volume "${REPO_ROOT}:${REPO_ROOT}")
envs=(--env HOME=/tmp --env "KGGML_WERROR=${KGGML_WERROR:-}")
target=()
[[ "${platform}" == linux-x86_64 ]] || target=(--target "${platform}")
build=(./kggml-runtime/native/scripts/build-host.sh --no-tests --build-dir build/native-release-baseline
  --install build/native-release-install ${target[@]+"${target[@]}"})
script="$(printf '%q ' "${build[@]}")"
for engine in whisper llama diffusion upscaler transcribe; do
  [[ ${engines} -eq 1 ]] || break
  engine_build=("./kggml-${engine}/native/scripts/build-host.sh" --no-tests --runtime-dir build/native-release-baseline
    --build-dir "build/native-${engine}-release-baseline" --install build/native-release-install
    ${target[@]+"${target[@]}"})
  script+=" && $(printf '%q ' "${engine_build[@]}")"
done
[[ ${vulkan} -eq 0 ]] || script+=" && ./kggml-runtime-vulkan/native/scripts/build-host.sh"

echo "==> ${platform} release runtime$([[ ${engines} -eq 0 ]] || echo ' + engines')$([[ ${vulkan} -eq 0 ]] || echo ' + desktop Vulkan add-on') in ${image}"
# Fresh trees: a CMake cache written by a host build points at the host's compilers, and the reverse.
rm -rf "${REPO_ROOT}/build/native-release-baseline" "${REPO_ROOT}/build/native-release-install" \
  "${REPO_ROOT}"/build/native-{whisper,llama,diffusion,upscaler,transcribe}-release-baseline
if [[ ${vulkan} -eq 1 ]]; then
  rm -rf "${REPO_ROOT}/build/native-vulkan-linux-x64" "${REPO_ROOT}/build/native-vulkan-jvm"
  trap 'rm -rf "${REPO_ROOT}/build/native-vulkan-linux-x64"' EXIT
fi
docker run --rm --user "$(id -u):$(id -g)" "${mounts[@]}" "${envs[@]}" --workdir "${REPO_ROOT}" "${image}" \
  bash -c "git config --global --add safe.directory '*' && ${script}"

audited=("${REPO_ROOT}/build/native-release-install/lib")
[[ ${vulkan} -eq 0 ]] || audited+=("${REPO_ROOT}/build/native-vulkan-jvm/kggml/native-addons/linux-x86_64/ggml-vulkan")
# On the host: its readelf reads the version references of an ELF file of any architecture.
"${REPO_ROOT}/scripts/ci/audit-glibc-baseline.sh" "${audited[@]}"
# The hardening of every release library the jars ship (#204; the CET note on x86_64 only, like the host audits).
cet=()
[[ "${platform}" != linux-x86_64 ]] || cet=(--cet)
"${REPO_ROOT}/scripts/ci/audit-hardening.sh" ${cet[@]+"${cet[@]}"} "${REPO_ROOT}/build/native-release-install/lib"
# Issue #389: each engine links the runtime's ggml dynamically and carries no copy of it, and its JNI bridge links the
# engine (readelf only: it reads ELF files of any architecture).
if [[ ${engines} -eq 1 ]]; then
  lib="${REPO_ROOT}/build/native-release-install/lib"
  # llama_mtmd / llama_agent: kggml-llama-multimodal's (issue #450) and kggml-llama-agent's (issue #407) add-on
  # libraries, linking llama's library instead of the runtime;
  # diffusion_vocab_<name>: the tokenizer add-ons' data libraries, linking no Kggml or ggml library at all;
  # upscaler: kggml-upscaler (issue #292); transcribe: kggml-transcribe (issue #402); transcribe_fastconformer:
  # kggml-transcribe-fastconformer's add-on library (issue #403), linking transcribe's library and ggml.
  for engine in whisper llama llama_mtmd llama_agent diffusion diffusion_vocab_t5 diffusion_vocab_umt5 diffusion_vocab_qwen \
    diffusion_vocab_mistral upscaler transcribe transcribe_fastconformer; do
    core="${lib}/libkggml_${engine}.so.0"
    jni="${lib}/libkggml_${engine}_jni.so"
    [[ -f "${core}" && -f "${jni}" ]] || {
      echo "FAIL: ${engine}: libkggml_${engine}.so.0 / libkggml_${engine}_jni.so missing in ${lib}" >&2
      exit 1
    }
    needed="$(readelf -d "${core}" | sed -n 's/.*NEEDED.*\[\(.*\)\].*/\1/p')"
    deps=(libggml-base.so libggml.so libkggml_runtime.so)
    [[ "${engine}" != llama_mtmd && "${engine}" != llama_agent ]] || deps=(libggml-base.so libkggml_llama.so)
    [[ "${engine}" != transcribe_fastconformer ]] || deps=(libggml-base.so libkggml_transcribe.so)
    if [[ "${engine}" == diffusion_vocab_* ]]; then
      deps=()
      if grep -Eq '^lib(ggml|kggml_)' <<<"${needed}"; then
        echo "FAIL: libkggml_${engine} links a Kggml / ggml library (it is data only): $(echo "${needed}" | xargs)" >&2
        exit 1
      fi
    fi
    for dep in ${deps[@]+"${deps[@]}"}; do
      grep -q "^${dep}\." <<<"${needed}" || {
        echo "FAIL: libkggml_${engine} does not link ${dep} dynamically (NEEDED: $(echo "${needed}" | xargs))" >&2
        exit 1
      }
    done
    # Captured first: grep -q on a pipe can end it early, and pipefail would then turn a match into a failure.
    defined="$(readelf --dyn-syms -W "${core}" | awk '$7 != "UND" {print $8}')"
    if grep -Eq '^(ggml_init|gguf_init_empty)(@|$)' <<<"${defined}"; then
      echo "FAIL: libkggml_${engine} defines ggml symbols (a ggml copy)" >&2
      exit 1
    fi
    jni_needed="$(readelf -d "${jni}")"
    grep -q "NEEDED.*\[libkggml_${engine}\.so\." <<<"${jni_needed}" || {
      echo "FAIL: libkggml_${engine}_jni does not link libkggml_${engine}" >&2
      exit 1
    }
  done
  echo "engine linkage audit (${platform}): OK"
fi
# The add-on's own audit reads the preset tree's compile_commands.json, so it runs before the EXIT trap removes it.
[[ ${vulkan} -eq 0 ]] || "${REPO_ROOT}/scripts/ci/audit-gpu-addon.sh" vulkan --desktop linux-x86_64
