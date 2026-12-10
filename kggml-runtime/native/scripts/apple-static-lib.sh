#!/usr/bin/env bash
# Shared by the Apple static build scripts (issue #285): kggml-runtime/native/scripts/build-apple-static.sh and the
# engines' native/scripts/build-apple-static.sh. Sourced, not run.
#
# Every Apple slice of a Kggml native library is ONE prelinked static archive (cmake/kggml-prelink-apple.sh), copied
# to <repo>/build/native-apple/<slice>/lib<name>.a, where the Apple klibs pick it up (cinterop -staticLibrary):
#   CMake preset           slice                  Kotlin/Native target
#   ios-device             ios-arm64              iosArm64
#   ios-simulator-arm64    ios-arm64-simulator    iosSimulatorArm64
#   macos-static           macos-arm64            macosArm64 (#93)
# KGGML_APPLE_PRESETS (space-separated presets, default all three) limits a build to some slices: pull request CI
# builds `ios-simulator-arm64 macos-static` (the tested slices) and leaves the iOS device slice to the full matrix.

# shellcheck disable=SC2034 # used by the scripts that source this file
KGGML_APPLE_OUT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/build/native-apple"

kggml_apple_require_xcode() {
  if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "$(basename "$0") must run on macOS with Xcode installed" >&2
    exit 1
  fi
  command -v xcodebuild >/dev/null || {
    echo "xcodebuild not found" >&2
    exit 1
  }
}

# kggml_apple_slice <preset>: the slice directory name of a CMake preset.
kggml_apple_slice() {
  case "$1" in
    ios-device) echo ios-arm64 ;;
    ios-simulator-arm64) echo ios-arm64-simulator ;;
    macos-static) echo macos-arm64 ;;
    *)
      echo "unknown Apple preset: $1" >&2
      return 1
      ;;
  esac
}

# The CMake presets to build (KGGML_APPLE_PRESETS, default every slice), checked when this file is sourced.
read -r -a KGGML_APPLE_PRESET_LIST <<<"${KGGML_APPLE_PRESETS:-ios-device ios-simulator-arm64 macos-static}"
for _kggml_preset in "${KGGML_APPLE_PRESET_LIST[@]}"; do
  kggml_apple_slice "${_kggml_preset}" >/dev/null || exit 2
done
unset _kggml_preset

# kggml_apple_ccache_args <build dir>: with KGGML_APPLE_CCACHE=1 and ccache on PATH, prints the CMake arguments that
# route the Xcode generator's compiles through ccache (CI: ci.yml macOS job, native-cache.yml). The Xcode generator
# ignores CMAKE_<LANG>_COMPILER_LAUNCHER, so its CC / CXX build settings point at wrappers running ccache with Xcode's
# clang; linking stays on clang itself. Only ccache's configuration changes (sloppiness for Xcode's index store and
# clang modules, depend mode), never the compile flags, so the archives are the ones a plain build produces.
# Without ccache it prints -U arguments instead, so a build tree configured with the wrappers before drops them.
kggml_apple_ccache_args() {
  local build_dir="$1" wrappers clang clangxx ccache_bin
  local -a clear=(-UCMAKE_XCODE_ATTRIBUTE_CC -UCMAKE_XCODE_ATTRIBUTE_CXX -UCMAKE_XCODE_ATTRIBUTE_LD
    -UCMAKE_XCODE_ATTRIBUTE_LDPLUSPLUS)
  if [[ "${KGGML_APPLE_CCACHE:-0}" != "1" ]]; then
    printf '%s\n' "${clear[@]}"
    return 0
  fi
  ccache_bin="$(command -v ccache)" || {
    echo "KGGML_APPLE_CCACHE=1 but ccache is not on PATH; building without it" >&2
    printf '%s\n' "${clear[@]}"
    return 0
  }
  clang="$(xcrun -f clang)"
  clangxx="$(xcrun -f clang++)"
  wrappers="${build_dir}/ccache-launchers"
  mkdir -p "${wrappers}"
  local tool compiler
  for tool in cc cxx; do
    compiler="${clang}"
    if [[ "${tool}" == cxx ]]; then compiler="${clangxx}"; fi
    cat >"${wrappers}/${tool}" <<WRAPPER
#!/bin/sh
export CCACHE_SLOPPINESS="\${CCACHE_SLOPPINESS:-clang_index_store,modules,include_file_ctime,include_file_mtime,time_macros}"
export CCACHE_DEPEND="\${CCACHE_DEPEND:-true}"
exec "${ccache_bin}" "${compiler}" "\$@"
WRAPPER
    chmod +x "${wrappers}/${tool}"
  done
  printf '%s\n' "-DCMAKE_XCODE_ATTRIBUTE_CC=${wrappers}/cc" "-DCMAKE_XCODE_ATTRIBUTE_CXX=${wrappers}/cxx" \
    "-DCMAKE_XCODE_ATTRIBUTE_LD=${clang}" "-DCMAKE_XCODE_ATTRIBUTE_LDPLUSPLUS=${clangxx}"
}

# kggml_apple_build <native dir> <build dir> <preset> <lib name> [cmake args...]: configures and builds one slice,
# then copies its prelinked archive to build/native-apple/<slice>/lib<lib name>.a and prints that path.
kggml_apple_build() {
  local native_dir="$1" build_dir="$2" preset="$3" name="$4"
  shift 4
  local slice out arg ccache_args=()
  slice="$(kggml_apple_slice "${preset}")"
  echo "==> ${name} ${preset} (${slice})" >&2
  # (A read loop, not mapfile: macOS ships bash 3.2.)
  while IFS= read -r arg; do ccache_args+=("${arg}"); done < <(kggml_apple_ccache_args "${build_dir}")
  cmake -S "${native_dir}" --preset "${preset}" ${ccache_args[@]+"${ccache_args[@]}"} "$@" >&2
  cmake --build "${build_dir}" --config Release -- -quiet >&2
  local built="${build_dir}/apple-static/lib${name}.a"
  if [[ ! -f "${built}" ]]; then
    echo "${built} was not produced (kggml_apple_static_prelink)" >&2
    exit 1
  fi
  out="${KGGML_APPLE_OUT_ROOT}/${slice}/lib${name}.a"
  mkdir -p "$(dirname "${out}")"
  cp "${built}" "${out}"
  echo "    ${out} ($(du -h "${out}" | cut -f1))" >&2
  echo "${out}"
}

# kggml_apple_require_symbols <archive> <symbol>...: each symbol is defined globally in the archive.
kggml_apple_require_symbols() {
  local archive="$1" exports sym
  shift
  # (Captured to a variable first: `grep -q` closing a pipe early would trip `set -o pipefail`.)
  exports="$(nm -gU "${archive}" 2>/dev/null | awk 'NF >= 3 {print $3}' | sort -u)"
  for sym in "$@"; do
    grep -qx -- "${sym}" <<<"${exports}" || {
      echo "$(basename "${archive}"): ${sym} is not defined globally" >&2
      exit 1
    }
  done
}

# kggml_apple_audit_engine <engine archive> <runtime archive> <forbidden prefix regex|"">: the engine archive leaves
# ggml unresolved (references it, defines none of the runtime's global ggml / gguf symbols), ships no test hooks and
# defines no symbol of another engine (prefix regex, e.g. '^_(llama|mtmd|sd)_').
kggml_apple_audit_engine() {
  local engine="$1" runtime="$2" forbidden="$3" name defined undefined ggml_api dups
  name="$(basename "${engine}")"
  defined="$(nm -gU "${engine}" 2>/dev/null | awk 'NF >= 3 {print $3}' | sort -u)"
  undefined="$(nm -u "${engine}" 2>/dev/null | awk 'NF >= 1 {print $NF}' | sort -u)"
  ggml_api="$(nm -gU "${runtime}" 2>/dev/null | awk 'NF >= 3 {print $3}' | grep -E '^_(ggml|gguf)_' | sort -u)"
  grep -qE '^_ggml_' <<<"${undefined}" || {
    echo "${name} does not reference ggml (expected unresolved ggml symbols)" >&2
    exit 1
  }
  dups="$(comm -12 <(echo "${defined}") <(echo "${ggml_api}"))"
  if [[ -n "${dups}" ]]; then
    echo "${dups}" | head -n 20 >&2
    echo "${name} embeds ggml symbols" >&2
    exit 1
  fi
  if grep -Eq '^_kggml_[a-z]+_test_' <<<"${defined}"; then
    echo "${name} exports test hooks" >&2
    exit 1
  fi
  if [[ -n "${forbidden}" ]] && grep -Eq "${forbidden}" <<<"${defined}"; then
    grep -E "${forbidden}" <<<"${defined}" | head -n 20 >&2
    echo "${name} defines symbols of another engine (${forbidden})" >&2
    exit 1
  fi
}
