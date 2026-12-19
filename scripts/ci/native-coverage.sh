#!/usr/bin/env bash
# Source-based line / branch coverage of Kggml's own C/C++ code by the native CTest suites (#204), report-only.
#
# Builds the runtime and the three engines with Clang and KGGML_COVERAGE=ON (kggml-common.cmake:
# -fprofile-instr-generate -fcoverage-mapping) into build/native-coverage and build/native-<engine>-coverage (the host
# presets with the build tree, compiler and runtime location overridden), runs their CTest suites, merges the raw
# profiles and writes an llvm-cov report of the first-party sources only (kggml-*/native/{src,jni,shared}; never
# third_party/, the tests or generated files):
#   build/reports/native-coverage/index.html   per-file / per-line HTML report
#   build/reports/native-coverage/summary.txt  llvm-cov report table (also printed, and added to the job summary in CI)
# It fails only when a build or a test fails; there is no floor yet (scripts/ci/coverage-floor.env is Kover's).
# Linux hosts with Clang and llvm-profdata / llvm-cov (scripts/ci/setup/linux.sh --fuzz installs both); CI: the
# nightly / ci:full `sanitizers` job (artifact `native-coverage`); ci-local.sh step `--only coverage` (sub-step n-cov).
#
# Usage: scripts/ci/native-coverage.sh [--clean]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

clean=0
case "${1:-}" in
  "") ;;
  --clean) clean=1 ;;
  -h | --help)
    sed -n '2,15p' "$0"
    exit 0
    ;;
  *)
    echo "unknown argument: $1 (usage: $0 [--clean])" >&2
    exit 2
    ;;
esac

[[ "$(uname -s)" == Linux ]] || {
  echo "native-coverage: Linux hosts only" >&2
  exit 2
}
# Prints the first of the given tools found on PATH, or fails.
find_tool() {
  local tool
  for tool in "$@"; do
    if command -v "${tool}" >/dev/null 2>&1; then
      echo "${tool}"
      return 0
    fi
  done
  return 1
}
cc="$(find_tool clang clang-18)" || {
  echo "native-coverage: clang not found (scripts/ci/setup/linux.sh --fuzz)" >&2
  exit 3
}
cxx="$(find_tool clang++ clang++-18)" || cxx="${cc/clang/clang++}"
# The profile format must match the compiler: prefer the LLVM tools of clang's own major version.
llvm_major="$("${cc}" -dumpversion 2>/dev/null | cut -d. -f1)"
llvm_bin="/usr/lib/llvm-${llvm_major}/bin"
profdata="$(find_tool "llvm-profdata-${llvm_major}" "${llvm_bin}/llvm-profdata" llvm-profdata llvm-profdata-18)" || {
  echo "native-coverage: llvm-profdata not found (scripts/ci/setup/linux.sh --fuzz)" >&2
  exit 3
}
cov="$(find_tool "llvm-cov-${llvm_major}" "${llvm_bin}/llvm-cov" llvm-cov llvm-cov-18)" || {
  echo "native-coverage: llvm-cov not found (scripts/ci/setup/linux.sh --fuzz)" >&2
  exit 3
}
jobs="$(nproc 2>/dev/null || echo 4)"

PROFILES="${REPO_ROOT}/build/native-coverage-profiles"
REPORT="${REPO_ROOT}/build/reports/native-coverage"
rm -rf "${PROFILES}" "${REPORT}"
mkdir -p "${PROFILES}" "${REPORT}"
# %m: one profile per instrumented binary, merged in place by concurrent processes; %p: per process.
export LLVM_PROFILE_FILE="${PROFILES}/%m-%p.profraw"

build_and_test() { # <native source dir> <build dir> [extra cmake args...]
  local src="$1" dir="$2"
  shift 2
  [[ ${clean} -eq 0 ]] || rm -rf "${dir}"
  echo "==> ${src} -> ${dir#"${REPO_ROOT}/"}"
  cmake -S "${src}" --preset linux-x64 -B "${dir}" -DCMAKE_C_COMPILER="${cc}" -DCMAKE_CXX_COMPILER="${cxx}" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo -DKGGML_COVERAGE=ON "$@"
  cmake --build "${dir}" -j "${jobs}"
  ctest --test-dir "${dir}" --output-on-failure -j "${jobs}"
}

runtime_dir="${REPO_ROOT}/build/native-coverage"
build_and_test kggml-runtime/native "${runtime_dir}" -DKGGML_RUNTIME_BUILD_TESTS=ON
for engine in whisper llama diffusion upscaler transcribe; do
  build_and_test "kggml-${engine}/native" "${REPO_ROOT}/build/native-${engine}-coverage" \
    -Dkggml-runtime_DIR="${runtime_dir}"
done

echo "==> Merging the profiles"
shopt -s nullglob
raw=("${PROFILES}"/*.profraw)
[[ ${#raw[@]} -gt 0 ]] || {
  echo "native-coverage: no profiles were written" >&2
  exit 1
}
"${profdata}" merge -sparse "${raw[@]}" -o "${PROFILES}/merged.profdata"

# Every instrumented binary: the shared libraries (the code under test) and the test executables.
objects=()
for dir in "${runtime_dir}" "${REPO_ROOT}"/build/native-{whisper,llama,diffusion,upscaler,transcribe}-coverage; do
  while IFS= read -r -d '' f; do objects+=("${f}"); done < <(
    find "${dir}/lib" "${dir}/bin" -maxdepth 1 -type f \( -name '*.so*' -o -perm -u+x \) ! -name '*.a' -print0 2>/dev/null
  )
done
args=()
for f in "${objects[@]:1}"; do args+=(-object "${f}"); done
ignore='(/third_party/|/_deps/|/tests/|/build/|/usr/)'

"${cov}" report "${objects[0]}" "${args[@]}" -instr-profile="${PROFILES}/merged.profdata" \
  -ignore-filename-regex="${ignore}" | tee "${REPORT}/summary.txt"
"${cov}" show "${objects[0]}" "${args[@]}" -instr-profile="${PROFILES}/merged.profdata" \
  -ignore-filename-regex="${ignore}" -format=html -show-line-counts-or-regions -output-dir="${REPORT}" >/dev/null
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  {
    echo "## Native coverage (first-party C/C++, CTest)"
    echo
    echo '```'
    tail -n 1 "${REPORT}/summary.txt"
    echo '```'
  } >>"${GITHUB_STEP_SUMMARY}"
fi
echo "native-coverage: report in ${REPORT#"${REPO_ROOT}/"}/index.html"
