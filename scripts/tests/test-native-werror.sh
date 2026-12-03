#!/usr/bin/env bash
# Tests for the first-party native warning flags in kggml-runtime/native/cmake/kggml-common.cmake (#204):
# KGGML_WARNING_FLAGS warn on Kggml's own sources only, KGGML_WERROR (CMake option or KGGML_WERROR environment
# variable, which overrides a cached value) turns them into errors, and upstream sources and SYSTEM headers stay
# unaffected. Builds a throwaway CMake project that includes kggml-common.cmake with a seeded warning.
#
# Needs cmake and a C++ compiler on PATH; exits 3 without them.
# Usage: scripts/tests/test-native-werror.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
COMMON="${REPO_ROOT}/kggml-runtime/native/cmake/kggml-common.cmake"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

command -v cmake >/dev/null 2>&1 || exit 3
command -v c++ >/dev/null 2>&1 || command -v clang++ >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1 || exit 3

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

src="${WORK}/src"
mkdir -p "${src}/vendor"
cat >"${src}/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.24)
project(kggml_werror_probe LANGUAGES CXX)
include("${COMMON}")
# First-party code: gets KGGML_WARNING_FLAGS.
add_library(own STATIC own.cpp)
kggml_target_warnings(own)
# Upstream code compiled in the same tree: never gets the flags.
add_library(upstream STATIC upstream.cpp)
# First-party code that includes a third-party header through a SYSTEM include directory.
add_library(uses_vendor STATIC uses_vendor.cpp)
target_include_directories(uses_vendor SYSTEM PRIVATE vendor)
kggml_target_warnings(uses_vendor)
# The engines' pattern: first-party and upstream sources in one target, the flags set per first-party source.
add_library(mixed STATIC mixed_own.cpp mixed_upstream.cpp)
set_source_files_properties(mixed_own.cpp PROPERTIES COMPILE_OPTIONS "\${KGGML_LIBRARY_WARNING_FLAGS}")
EOF
cat >"${src}/mixed_own.cpp" <<'EOF'
int kggml_mixed(int x) {
    return x * 3;
}
EOF
cat >"${src}/mixed_upstream.cpp" <<'EOF'
int mixed_upstream_value = 1;
int mixed_upstream(int x) {
    int mixed_upstream_value = x * 2;
    return mixed_upstream_value;
}
EOF
# -Wshadow (one of the flags kggml-common.cmake adds on top of -Wall -Wextra -Wpedantic).
cat >"${src}/own.cpp" <<'EOF'
int kggml_probe_value = 1;
int kggml_probe(int x) {
    int kggml_probe_value = x * 2;
    return kggml_probe_value;
}
EOF
cat >"${src}/upstream.cpp" <<'EOF'
int upstream_value = 1;
int upstream(int x) {
    int upstream_value = x * 2;
    return upstream_value;
}
EOF
cat >"${src}/vendor/vendor.h" <<'EOF'
inline int vendor_value = 1;
inline int vendor(int x) {
    int vendor_value = x * 2;
    return vendor_value;
}
EOF
cat >"${src}/uses_vendor.cpp" <<'EOF'
#include <vendor.h>
int uses_vendor(int x) { return vendor(x); }
EOF

generator=()
if command -v ninja >/dev/null 2>&1; then generator=(-G Ninja); fi

# build <tree> <env assignments...> -- <cmake args...>: configures and builds, output in <tree>.log.
build() {
  local tree="$1"
  shift
  local envs=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do
    envs+=("$1")
    shift
  done
  shift
  {
    env -u KGGML_WERROR ${envs[@]+"${envs[@]}"} cmake -S "${src}" -B "${tree}" ${generator[@]+"${generator[@]}"} "$@" \
      && env -u KGGML_WERROR ${envs[@]+"${envs[@]}"} cmake --build "${tree}"
  } >"${tree}.log" 2>&1
}

if build "${WORK}/off" --; then
  if grep -q "own\.cpp:[0-9:]* warning:.*shadow" "${WORK}/off.log"; then
    ok "default (KGGML_WERROR off): own sources warn, build passes"
  else
    ko "default build should report the seeded -Wshadow warning"
    cat "${WORK}/off.log" >&2
  fi
  if grep -q "\(upstream\.cpp\|vendor\.h\):[0-9:]* warning:" "${WORK}/off.log"; then
    ko "upstream sources must not get KGGML_WARNING_FLAGS"
  else
    ok "upstream sources and SYSTEM headers get no Kggml warnings"
  fi
else
  ko "default build (KGGML_WERROR off) passes"
  cat "${WORK}/off.log" >&2
fi

if build "${WORK}/env-on" KGGML_WERROR=1 --; then
  ko "KGGML_WERROR=1 must fail on the seeded warning"
elif grep -q "own\.cpp:[0-9:]* error:" "${WORK}/env-on.log" && ! grep -q "\(upstream\.cpp\|vendor\.h\):[0-9:]* error:" "${WORK}/env-on.log"; then
  ok "KGGML_WERROR=1 (environment) fails on a first-party warning only"
else
  ko "KGGML_WERROR=1 failed for the wrong reason"
  cat "${WORK}/env-on.log" >&2
fi

if build "${WORK}/opt-on" -- -DKGGML_WERROR=ON; then
  ko "-DKGGML_WERROR=ON must fail on the seeded warning"
else
  ok "-DKGGML_WERROR=ON (CMake option) fails on a first-party warning"
fi

# The environment overrides a cached value, so a reused build tree follows it.
if build "${WORK}/opt-on" KGGML_WERROR=0 --; then
  ok "KGGML_WERROR=0 in the environment overrides a cached ON"
else
  ko "KGGML_WERROR=0 should turn a cached ON off"
  cat "${WORK}/opt-on.log" >&2
fi

# A clean first-party tree passes with warnings as errors, even though upstream code and a SYSTEM header warn.
cat >"${src}/own.cpp" <<'EOF'
int kggml_probe(int x) {
    return x * 2;
}
EOF
if build "${WORK}/clean" KGGML_WERROR=1 --; then
  ok "KGGML_WERROR=1 passes a warning-free first-party tree (upstream + SYSTEM header warnings ignored)"
else
  ko "KGGML_WERROR=1 should pass a warning-free first-party tree"
  cat "${WORK}/clean.log" >&2
fi

# Mixed target: a warning in its first-party source fails, its upstream source never does.
cat >"${src}/mixed_own.cpp" <<'EOF'
int kggml_mixed_value = 1;
int kggml_mixed(int x) {
    int kggml_mixed_value = x * 3;
    return kggml_mixed_value;
}
EOF
if build "${WORK}/clean" KGGML_WERROR=1 --; then
  ko "KGGML_WERROR=1 must fail on a warning in a mixed target's first-party source"
elif grep -q "mixed_own\.cpp:[0-9:]* error:" "${WORK}/clean.log" && ! grep -q "mixed_upstream\.cpp:[0-9:]* error:" "${WORK}/clean.log"; then
  ok "mixed target (per-source flags): a first-party warning fails, the upstream source stays silent"
else
  ko "mixed target failed for the wrong reason"
  cat "${WORK}/clean.log" >&2
fi

echo "test-native-werror: ${passed} passed, ${failed} failed"
[[ "${failed}" -eq 0 ]]
