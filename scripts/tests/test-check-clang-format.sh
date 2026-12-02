#!/usr/bin/env bash
# Tests for scripts/ci/check-clang-format.sh (#142): a formatted first-party tree passes, a misformatted first-party
# file fails, third_party/ and untracked/non-C++ files are ignored, --fix repairs the tree without touching
# third_party/, and a clang-format of the wrong major version is rejected.
#
# Needs the pinned clang-format (scripts/ci/check-clang-format.sh --find); exits 3 without it.
# Usage: scripts/tests/test-check-clang-format.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CHECK="${REPO_ROOT}/scripts/ci/check-clang-format.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

"${CHECK}" --find >/dev/null || exit 3

passed=0
failed=0
ok() { echo "  ok   $1"; passed=$((passed + 1)); }
ko() { echo "  FAIL $1" >&2; failed=$((failed + 1)); }

repo="${WORK}/repo"
mkdir -p "${repo}/kggml-demo/native/src" "${repo}/kggml-demo/native/tests" "${repo}/kggml-demo/native/third_party/up"
cp "${REPO_ROOT}/.clang-format" "${repo}/"
cat > "${repo}/kggml-demo/native/src/good.cpp" <<'EOF'
#include "good.hpp"

namespace kggml::demo {

int twice(const int & value) noexcept {
    return value * 2;
}

} // namespace kggml::demo
EOF
cat > "${repo}/kggml-demo/native/tests/good.hpp" <<'EOF'
#pragma once

void touch(const char * where) noexcept;
EOF
# Third-party and non-C++ files are never checked, however they are formatted.
printf 'int   upstream( char*p ){return 0;}\n' > "${repo}/kggml-demo/native/third_party/up/upstream.cpp"
printf 'int   x( char*p ){return 0;}\n' > "${repo}/kggml-demo/native/src/notes.txt"
git -C "${repo}" init -q
git -C "${repo}" add -A

run() { KGGML_CLANG_FORMAT_ROOT="${repo}" "${CHECK}" "$@"; }

if run >/dev/null 2>&1; then ok "formatted first-party tree passes (third_party/ and .txt ignored)"; else ko "formatted tree passes"; fi

listed="$(run --list)"
if [[ "${listed}" == $'kggml-demo/native/src/good.cpp\nkggml-demo/native/tests/good.hpp' ]]; then
  ok "--list names only first-party C/C++ sources"
else
  ko "--list names only first-party C/C++ sources (got: ${listed})"
fi

printf 'int   bad( char*p ){return 0;}\n' > "${repo}/kggml-demo/native/src/bad.cpp"
if run >/dev/null 2>&1; then ok "an untracked misformatted file is ignored"; else ko "untracked file ignored"; fi

git -C "${repo}" add kggml-demo/native/src/bad.cpp
if out="$(run 2>&1)"; then
  ko "a misformatted first-party file fails the check"
elif grep -q 'bad.cpp' <<<"${out}" && grep -q -- '--fix' <<<"${out}"; then
  ok "a misformatted first-party file fails the check and names the file and the fix"
else
  ko "misformatted file output names the file and the fix (got: ${out})"
fi

# Non-ASCII names: plain `git ls-files` would quote them ("caf\303\251.cpp") and the extension filter would drop them.
printf 'int   accent( char*p ){return 0;}\n' > "${repo}/kggml-demo/native/src/café.cpp"
git -C "${repo}" add "kggml-demo/native/src/café.cpp"
if out="$(run 2>&1)"; then
  ko "a misformatted non-ASCII-named first-party file fails the check"
elif grep -q 'café.cpp' <<<"${out}"; then
  ok "a misformatted non-ASCII-named first-party file fails the check"
else
  ko "non-ASCII-named file is checked (got: ${out})"
fi

upstream_before="$(cat "${repo}/kggml-demo/native/third_party/up/upstream.cpp")"
run --fix >/dev/null
if run >/dev/null 2>&1; then ok "--fix makes the tree pass"; else ko "--fix makes the tree pass"; fi
if [[ "$(cat "${repo}/kggml-demo/native/src/bad.cpp")" == $'int bad(char * p) {\n    return 0;\n}' ]]; then
  ok "--fix applies the repository style (pointer spacing, 4-space indent)"
else
  ko "--fix applies the repository style (got: $(cat "${repo}/kggml-demo/native/src/bad.cpp"))"
fi
if [[ "$(cat "${repo}/kggml-demo/native/third_party/up/upstream.cpp")" == "${upstream_before}" ]]; then
  ok "--fix never touches third_party/"
else
  ko "--fix never touches third_party/"
fi

fake="${WORK}/fake-clang-format"
printf '#!/bin/sh\necho "Ubuntu clang-format version 17.0.6"\n' > "${fake}"
chmod +x "${fake}"
set +e
KGGML_CLANG_FORMAT="${fake}" KGGML_CLANG_FORMAT_ROOT="${repo}" "${CHECK}" >/dev/null 2>&1
status=$?
set -e
if [[ ${status} -eq 3 ]]; then ok "a clang-format of another major version is rejected (exit 3)"; else ko "wrong major version rejected (exit ${status})"; fi

# A relative KGGML_CLANG_FORMAT must still work after the script changes into the repository.
mkdir -p "${WORK}/caller/tools"
ln -s "$("${CHECK}" --find)" "${WORK}/caller/tools/clang-format"
if (cd "${WORK}/caller" && KGGML_CLANG_FORMAT=./tools/clang-format KGGML_CLANG_FORMAT_ROOT="${repo}" "${CHECK}" >/dev/null 2>&1); then
  ok "a relative KGGML_CLANG_FORMAT path is resolved before changing directory"
else
  ko "a relative KGGML_CLANG_FORMAT path is resolved before changing directory"
fi
found="$(cd "${WORK}/caller" && KGGML_CLANG_FORMAT=./tools/clang-format "${CHECK}" --find)"
if [[ "${found}" == /* ]]; then ok "--find prints an absolute path"; else ko "--find prints an absolute path (got: ${found})"; fi

rm "${repo}/.clang-format"
if run >/dev/null 2>&1; then ko "a missing .clang-format fails"; else ok "a missing .clang-format fails"; fi

echo "test-check-clang-format: ${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
