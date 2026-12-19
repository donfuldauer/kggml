#!/usr/bin/env bash
# Verifies the transcribe.cpp submodule HEAD matches KGGML_TRANSCRIBE_UPSTREAM_COMMIT in
# kggml-transcribe/native/CMakeLists.txt and NOTICE. Shared by CI and ./scripts/ci-local.sh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

actual="$(git -C kggml-transcribe/native/third_party/transcribe.cpp rev-parse HEAD)"
pinned="$(sed -n 's/^set(KGGML_TRANSCRIBE_UPSTREAM_COMMIT "\([0-9a-f]\{40\}\)")$/\1/p' kggml-transcribe/native/CMakeLists.txt)"
echo "submodule=${actual} pinned=${pinned}"
if [[ -z "${pinned}" ]]; then
  echo "KGGML_TRANSCRIBE_UPSTREAM_COMMIT not found in kggml-transcribe/native/CMakeLists.txt" >&2
  exit 1
fi
if [[ "${actual}" != "${pinned}" ]]; then
  echo "transcribe.cpp submodule (${actual}) does not match pinned commit (${pinned})" >&2
  exit 1
fi
if ! grep -q "${pinned}" NOTICE; then
  echo "pinned transcribe.cpp commit ${pinned} is not recorded in NOTICE" >&2
  exit 1
fi
echo "transcribe.cpp pin: OK"
