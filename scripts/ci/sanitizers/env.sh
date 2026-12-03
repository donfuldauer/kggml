#!/usr/bin/env bash
# Sanitizer runtime options for the native CTest suites (issue #138). Source it, then call
#   kggml_sanitizer_env asan|tsan
# to export ASAN_OPTIONS / UBSAN_OPTIONS / LSAN_OPTIONS (asan) or TSAN_OPTIONS (tsan). Values already set in the
# environment win, so a developer can override them for one run. The *-asan / *-tsan CMake test presets carry the same
# values for `ctest --preset`.
kggml_sanitizer_env() {
  local kind="$1"
  local supp_dir
  supp_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  case "${kind}" in
    asan)
      # Apple clang ships no LeakSanitizer.
      local leaks=1
      [[ "$(uname -s)" == Darwin ]] && leaks=0
      export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=${leaks}:abort_on_error=1:strict_string_checks=1:detect_stack_use_after_return=1}"
      export UBSAN_OPTIONS="${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1:suppressions=${supp_dir}/ubsan.supp}"
      export LSAN_OPTIONS="${LSAN_OPTIONS:-suppressions=${supp_dir}/lsan.supp}"
      ;;
    tsan)
      export TSAN_OPTIONS="${TSAN_OPTIONS:-halt_on_error=1:second_deadlock_stack=1:suppressions=${supp_dir}/tsan.supp}"
      ;;
    *)
      echo "kggml_sanitizer_env: unknown sanitizer build '${kind}' (asan|tsan)" >&2
      return 2
      ;;
  esac
}
