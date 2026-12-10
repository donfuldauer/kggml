#!/usr/bin/env bash
# Tests for scripts/ci/audit-glibc-baseline.sh (#329) on throwaway ELF shared libraries built with the host compilers:
# a library that needs only old glibc symbols passes, and each version above a (lowered) baseline fails and names the
# symbol that needs it: GLIBC_ (C), GLIBCXX_ (C++), and with the default baseline a symbol new in glibc 2.38 when the
# host's glibc has it. A directory argument audits every library in it; a non-ELF file and a missing path fail.
# Linux only.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AUDIT="${REPO_ROOT}/scripts/ci/audit-glibc-baseline.sh"
if [[ "$(uname -s)" != Linux ]]; then
  echo "test-audit-glibc-baseline: Linux only, skipped"
  exit 0
fi
CC="${CC:-cc}"
CXX="${CXX:-c++}"
for compiler in "${CC}" "${CXX}"; do
  command -v "${compiler}" >/dev/null 2>&1 || {
    echo "test-audit-glibc-baseline: no compiler (${compiler})" >&2
    exit 1
  }
done
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

passed=0
failed=0
ok() {
  echo "  ok   $1"
  passed=$((passed + 1))
}
ko() {
  echo "  FAIL $1" >&2
  failed=$((failed + 1))
}

expect_pass() { # <description> <audit args...>
  local description="$1"
  shift
  if "${AUDIT}" "$@" >"${WORK}/out.txt" 2>&1; then ok "${description}"; else
    ko "${description}"
    cat "${WORK}/out.txt" >&2
  fi
}

expect_fail() { # <description> <expected output> <audit args...>
  local description="$1" expected="$2"
  shift 2
  if "${AUDIT}" "$@" >"${WORK}/out.txt" 2>&1; then
    ko "${description} (passed)"
  elif grep -q -- "${expected}" "${WORK}/out.txt"; then
    ok "${description}"
  else
    ko "${description} (no '${expected}' in the output)"
    cat "${WORK}/out.txt" >&2
  fi
}

mkdir -p "${WORK}/old" "${WORK}/cxx" "${WORK}/new"
# strlen: versioned since the first glibc of every architecture (GLIBC_2.2.5 on x86_64, GLIBC_2.17 on aarch64).
cat >"${WORK}/old.c" <<'C'
#include <string.h>
unsigned long kggml_test_len(const char * s) { return strlen(s); }
C
"${CC}" -shared -fPIC -O1 -o "${WORK}/old/libold.so" "${WORK}/old.c"
# std::string: imports GLIBCXX_ symbols from libstdc++.
cat >"${WORK}/cxx.cpp" <<'CPP'
#include <string>
extern "C" unsigned long kggml_test_cxx(const char * s) { return std::string(s).append("!").size(); }
CPP
"${CXX}" -shared -fPIC -O1 -o "${WORK}/cxx/libcxx.so" "${WORK}/cxx.cpp"
oldest="$(readelf -VW "${WORK}/old/libold.so" | sed -n 's/.*Name: GLIBC_\([0-9.]*\) .*/\1/p' | sort -V | head -n 1)"

expect_pass "a library needing only old glibc symbols passes" "${WORK}/old/libold.so"
expect_pass "a directory is audited library by library" "${WORK}/old"
expect_fail "a GLIBC_ version above the baseline fails and names the symbol" "needs GLIBC_${oldest}.*strlen" \
  --glibc 2.0 "${WORK}/old/libold.so"
expect_fail "a GLIBCXX_ version above the baseline fails" "libcxx.so needs GLIBCXX_" \
  --glibcxx 3.4 "${WORK}/cxx"
expect_pass "the C++ library passes a baseline above its versions" --glibcxx 99 --cxxabi 99 "${WORK}/cxx/libcxx.so"
echo "not an ELF file" >"${WORK}/new/libtext.so"
expect_fail "a file that is not an ELF library fails" "not an ELF file" "${WORK}/new/libtext.so"
expect_fail "a missing path fails" "does not exist" "${WORK}/missing"
rm -f "${WORK}/new/libtext.so"
expect_fail "a directory without libraries fails" "no shared libraries" "${WORK}/new"

# strlcpy is new in glibc 2.38: on such a host, a library calling it is above the default baseline (2.35).
cat >"${WORK}/new.c" <<'C'
#define _DEFAULT_SOURCE
#include <string.h>
unsigned long kggml_test_copy(char * d, const char * s, unsigned long n) { return strlcpy(d, s, n); }
C
if "${CC}" -shared -fPIC -O1 -Werror=implicit-function-declaration -o "${WORK}/new/libnew.so" "${WORK}/new.c" \
  2>/dev/null; then
  expect_fail "a symbol new in glibc 2.38 fails the default baseline" "libnew.so needs GLIBC_2.38.*strlcpy" \
    "${WORK}/new/libnew.so"
else
  echo "  skip a symbol new in glibc 2.38 (the host glibc has no strlcpy)"
fi

echo "test-audit-glibc-baseline: ${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
