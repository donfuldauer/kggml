#!/usr/bin/env bash
# Verifies the ggml submodule HEAD matches KGGML_GGML_PINNED_COMMIT in CMakeLists.txt and NOTICE, and that the Kggml
# patches of ggml's OpenCL backend (kggml-runtime-opencl/native/cmake/kggml-ggml-opencl-patch.cmake, #156) and Vulkan
# backend (kggml-runtime-vulkan/native/cmake/kggml-ggml-vulkan-patch.cmake, #157) and Metal backend
# (kggml-runtime/native/cmake/kggml-ggml-metal.cmake, #243) still apply to the pinned ggml, so a ggml bump that breaks
# one fails here even on hosts without an Android NDK, Vulkan SDK or Xcode, and that the KleidiAI submodule is the
# release the pinned ggml's CPU backend expects (#412).
# Shared by CI (.github/workflows/ci.yml) and ./scripts/ci-local.sh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

actual="$(git -C kggml-runtime/native/third_party/ggml rev-parse HEAD)"
pinned="$(sed -n 's/^set(KGGML_GGML_PINNED_COMMIT "\([0-9a-f]\{40\}\)")$/\1/p' kggml-runtime/native/CMakeLists.txt)"
echo "submodule=${actual} pinned=${pinned}"
if [[ -z "${pinned}" ]]; then
  echo "KGGML_GGML_PINNED_COMMIT not found in kggml-runtime/native/CMakeLists.txt" >&2
  exit 1
fi
if [[ "${actual}" != "${pinned}" ]]; then
  echo "ggml submodule (${actual}) does not match pinned commit (${pinned})" >&2
  exit 1
fi
if ! grep -q "${pinned}" NOTICE; then
  echo "pinned ggml commit ${pinned} is not recorded in NOTICE" >&2
  exit 1
fi
# KleidiAI (#412): the submodule ggml's CPU backend compiles instead of downloading must be the release the pinned
# ggml names (KLEIDIAI_COMMIT_TAG in src/ggml-cpu/CMakeLists.txt): a ggml bump that moves to another KleidiAI fails
# here until the submodule follows it.
kleidiai_dir=kggml-runtime/native/third_party/kleidiai
ggml_kleidiai="$(sed -n 's/^ *set(KLEIDIAI_COMMIT_TAG "v\([0-9.]*\)")$/\1/p' \
  kggml-runtime/native/third_party/ggml/src/ggml-cpu/CMakeLists.txt)"
if [[ -z "${ggml_kleidiai}" ]]; then
  echo "KLEIDIAI_COMMIT_TAG not found in ggml's src/ggml-cpu/CMakeLists.txt" >&2
  exit 1
fi
if [[ ! -f "${kleidiai_dir}/CMakeLists.txt" ]]; then
  echo "KleidiAI submodule not checked out: git submodule update --init ${kleidiai_dir}" >&2
  exit 1
fi
kleidiai_version="$(awk '/^project\(KleidiAI/ { p = 1 } p && $1 == "VERSION" { print $2; exit }' "${kleidiai_dir}/CMakeLists.txt")"
kleidiai_sha="$(git -C "${kleidiai_dir}" rev-parse HEAD)"
echo "kleidiai submodule=${kleidiai_sha} version=${kleidiai_version} ggml expects=${ggml_kleidiai}"
if [[ "${kleidiai_version}" != "${ggml_kleidiai}" ]]; then
  echo "KleidiAI submodule is ${kleidiai_version}, but the pinned ggml builds KleidiAI v${ggml_kleidiai}" >&2
  exit 1
fi
if ! grep -q "${kleidiai_sha}" NOTICE; then
  echo "pinned KleidiAI commit ${kleidiai_sha} is not recorded in NOTICE" >&2
  exit 1
fi
patched_dir="$(mktemp -d)"
trap 'rm -rf "${patched_dir}"' EXIT
cmake -DKGGML_OPENCL_SRC=kggml-runtime/native/third_party/ggml/src/ggml-opencl/ggml-opencl.cpp \
  -DKGGML_OPENCL_OUT="${patched_dir}/ggml-opencl.cpp" \
  -P kggml-runtime-opencl/native/cmake/kggml-ggml-opencl-patch.cmake
echo "ggml OpenCL patch (#156): applies"
cmake -DKGGML_VULKAN_SRC=kggml-runtime/native/third_party/ggml/src/ggml-vulkan/ggml-vulkan.cpp \
  -DKGGML_VULKAN_OUT="${patched_dir}/ggml-vulkan.cpp" \
  -P kggml-runtime-vulkan/native/cmake/kggml-ggml-vulkan-patch.cmake
echo "ggml Vulkan patch (#157): applies"
cmake -DKGGML_METAL_SRC=kggml-runtime/native/third_party/ggml/src/ggml-metal/ggml-metal-device.m \
  -DKGGML_METAL_OUT="${patched_dir}/ggml-metal-device.m" \
  -P kggml-runtime/native/cmake/kggml-ggml-metal.cmake
echo "ggml Metal patch (#243): applies"
echo "ggml pin: OK"
