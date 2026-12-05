#!/usr/bin/env bash
# Verifies the ggml submodule HEAD matches KGGML_GGML_PINNED_COMMIT in CMakeLists.txt and NOTICE, and that the Kggml
# patches of ggml's OpenCL backend (kggml-runtime-opencl/native/cmake/kggml-ggml-opencl-patch.cmake, #156) and Vulkan
# backend (kggml-runtime-vulkan/native/cmake/kggml-ggml-vulkan-patch.cmake, #157) and Metal backend
# (kggml-runtime/native/cmake/kggml-ggml-metal.cmake, #243) still apply to the pinned ggml, so a ggml bump that breaks
# one fails here even on hosts without an Android NDK, Vulkan SDK or Xcode.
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
