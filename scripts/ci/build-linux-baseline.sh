#!/usr/bin/env bash
# Builds the Linux desktop natives that ship in the JVM jars inside the pinned glibc-baseline container
# (scripts/ci/linux-baseline/Dockerfile: Ubuntu 22.04, glibc 2.35; issue #329), so what the jars need from the system
# does not follow the image of the build runner, then audits them with scripts/ci/audit-glibc-baseline.sh.
#
# Output (the same places as the host builds, so Gradle stages them with `-x :kggml-runtime:buildNativeHostRelease`):
#   build/native-release-install   the release runtime (:kggml-runtime:stageJvmNativeResources)
#   build/native-vulkan-jvm        with --vulkan: the desktop Vulkan add-on module (linux-x86_64 only, #92)
# The container's CMake trees never share a directory with a host build, whose configure would otherwise reuse the
# container's compilers: the runtime is configured in build/native-release-baseline, and the add-on's preset tree
# (build/native-vulkan-linux-x64) is removed again when the script exits, after the add-on audit
# (scripts/ci/audit-gpu-addon.sh vulkan --desktop linux-x86_64) has run here.
#
# Usage: scripts/ci/build-linux-baseline.sh <linux-x86_64|linux-aarch64> [--vulkan]
#   Needs Docker on an x86_64 Linux host (hosted ubuntu-* runners have it). The container runs as the calling user on
#   the checkout mounted at its own path.
#   KGGML_LINUX_BASELINE_IMAGE=<image> uses an image built beforehand instead of building the Dockerfile.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE_DIR="${REPO_ROOT}/scripts/ci/linux-baseline"

platform=""
vulkan=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    linux-x86_64 | linux-aarch64) platform="$1" ;;
    --vulkan) vulkan=1 ;;
    -h | --help)
      sed -n '2,18p' "$0"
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
  echo "usage: $0 <linux-x86_64|linux-aarch64> [--vulkan]" >&2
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
[[ ${vulkan} -eq 0 ]] || script+=" && ./kggml-runtime-vulkan/native/scripts/build-host.sh"

echo "==> ${platform} release runtime$([[ ${vulkan} -eq 0 ]] || echo ' + desktop Vulkan add-on') in ${image}"
# Fresh trees: a CMake cache written by a host build points at the host's compilers, and the reverse.
rm -rf "${REPO_ROOT}/build/native-release-baseline" "${REPO_ROOT}/build/native-release-install"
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
# The add-on's own audit reads the preset tree's compile_commands.json, so it runs before the EXIT trap removes it.
[[ ${vulkan} -eq 0 ]] || "${REPO_ROOT}/scripts/ci/audit-gpu-addon.sh" vulkan --desktop linux-x86_64
