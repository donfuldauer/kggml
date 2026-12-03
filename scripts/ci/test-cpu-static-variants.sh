#!/usr/bin/env bash
# Builds :kggml-runtime for the host with KGGML_CPU_STATIC_VARIANTS=ON (the iOS CPU variant mechanism, issue #161)
# into build/native-cpu-static, runs its CTest suite there (the variant this CPU supports best replaces the linked
# baseline; matmul kernels are checked against a float reference) and audits that the variants' ggml copies stay
# local to kggml_runtime.
#
# Hosts: macOS arm64 (apple_a11 / apple_a13 / apple_a15 variants, the iOS list, prelinked with ld64) and Linux x86_64
# (one x86_avx2 variant, prelinked with GNU ld + objcopy). Other hosts are skipped.
#
# Usage: scripts/ci/test-cpu-static-variants.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

case "$(uname -s)/$(uname -m)" in
  Darwin/arm64 | Linux/x86_64) ;;
  *)
    echo "test-cpu-static-variants.sh: $(uname -s)/$(uname -m) has no CPU static variant list; skipped"
    exit 0
    ;;
esac

build_dir="build/native-cpu-static"
./kggml-runtime/native/scripts/build-host.sh --clean --cpu-static-variants --build-dir "${build_dir}"
./scripts/ci/audit-host-linkage.sh "${build_dir}/lib"
echo "test-cpu-static-variants.sh: OK (${build_dir})"
