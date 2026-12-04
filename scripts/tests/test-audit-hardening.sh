#!/usr/bin/env bash
# Tests for scripts/ci/audit-hardening.sh (#204) on throwaway ELF shared libraries built with the host C compiler:
# a fully hardened library passes (with --cet on x86_64), and each seeded violation fails: lazy binding / no RELRO,
# an executable stack, no stack protector, and (x86_64, --cet) no IBT / SHSTK note. A directory argument audits every
# library in it. Linux only (the Mach-O check needs a macOS toolchain).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AUDIT="${REPO_ROOT}/scripts/ci/audit-hardening.sh"
if [[ "$(uname -s)" != Linux ]]; then
  echo "test-audit-hardening: Linux only, skipped"
  exit 0
fi
CC="${CC:-cc}"
command -v "${CC}" >/dev/null 2>&1 || {
  echo "test-audit-hardening: no C compiler (${CC})" >&2
  exit 1
}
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

# A function with a stack buffer, so -fstack-protector-all makes the library import __stack_chk_fail.
cat >"${WORK}/lib.c" <<'C'
#include <string.h>
int kggml_test_copy(const char * s) {
    char buf[64];
    strncpy(buf, s, sizeof buf - 1);
    buf[sizeof buf - 1] = '\0';
    return (int) strlen(buf);
}
C

cet_flags=()
cet_arg=()
if [[ "$(uname -m)" == x86_64 ]]; then
  cet_flags=(-fcf-protection=full)
  cet_arg=(--cet)
fi
# shellcheck disable=SC2054 # the commas belong to the -Wl,-z,... linker flags
hardened=(-fstack-protector-all ${cet_flags[@]+"${cet_flags[@]}"} -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack)

build() { # <name> <flags...>
  local name="$1"
  shift
  mkdir -p "${WORK}/${name}"
  "${CC}" -shared -fPIC -O1 -o "${WORK}/${name}/lib${name}.so" "${WORK}/lib.c" "$@"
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
  elif grep -qi -- "${expected}" "${WORK}/out.txt"; then
    ok "${description}"
  else
    ko "${description} (no '${expected}' in the output)"
    cat "${WORK}/out.txt" >&2
  fi
}

build good "${hardened[@]}"
expect_pass "hardened library passes" ${cet_arg[@]+"${cet_arg[@]}"} "${WORK}/good/libgood.so"
expect_pass "directory of hardened libraries passes" ${cet_arg[@]+"${cet_arg[@]}"} "${WORK}/good"

build lazy -fstack-protector-all ${cet_flags[@]+"${cet_flags[@]}"} -Wl,-z,norelro -Wl,-z,lazy -Wl,-z,noexecstack
expect_fail "lazy binding without RELRO fails" "relro" "${WORK}/lazy/liblazy.so"

build execstack -fstack-protector-all ${cet_flags[@]+"${cet_flags[@]}"} -Wl,-z,relro -Wl,-z,now -Wl,-z,execstack
expect_fail "executable stack fails" "stack" "${WORK}/execstack/libexecstack.so"

build nossp -fno-stack-protector ${cet_flags[@]+"${cet_flags[@]}"} -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack
expect_fail "no stack protector fails" "__stack_chk_fail" "${WORK}/nossp/libnossp.so"

if [[ ${#cet_arg[@]} -gt 0 ]]; then
  build nocet -fstack-protector-all -fcf-protection=none -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack
  expect_fail "no IBT / SHSTK note fails with --cet" "IBT\|SHSTK\|CET" --cet "${WORK}/nocet/libnocet.so"
  expect_pass "no IBT / SHSTK note passes without --cet" "${WORK}/nocet/libnocet.so"
fi

mkdir -p "${WORK}/mixed"
cp "${WORK}/good/libgood.so" "${WORK}/nossp/libnossp.so" "${WORK}/mixed/"
expect_fail "one unhardened library in a directory fails it" "nossp" "${WORK}/mixed"

echo "audit-hardening tests: ${passed} passed, ${failed} failed"
[[ ${failed} -eq 0 ]]
