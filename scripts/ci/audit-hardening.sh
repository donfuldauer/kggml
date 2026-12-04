#!/usr/bin/env bash
# Audits the hardening of shipped native libraries (#204; flags set by kggml-runtime/native/cmake/kggml-common.cmake,
# KGGML_HARDENING). Called by the linkage audits (audit-host-linkage.sh, audit-android-linkage.sh, the engines' audits)
# and usable on its own. Windows DLLs are audited by audit_pe_linkage.py (/guard:cf, /CETCOMPAT).
#
# ELF (Linux, Android), every shared library given or found in a given directory:
#   - full RELRO: a GNU_RELRO segment and BIND_NOW (DT_FLAGS BIND_NOW or DT_FLAGS_1 NOW)
#   - non-executable stack: GNU_STACK without E
#   - stack protector: imports __stack_chk_fail (every library Kggml ships has stack buffers)
#   - --cet: the x86 IBT + SHSTK feature note (-fcf-protection=full), checked on Linux x86_64 hosts
# Mach-O (macOS host): every dylib imports ___stack_chk_fail.
#
# Usage: scripts/ci/audit-hardening.sh [--cet] <dir-or-library>...
#   READELF / NM select the binutils (e.g. the NDK's llvm-readelf for Android, aarch64-linux-gnu-readelf).
set -euo pipefail

READELF="${READELF:-readelf}"
NM="${NM:-nm}"
cet=0
targets=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cet) cet=1 ;;
    -h | --help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *) targets+=("$1") ;;
  esac
  shift
done
[[ ${#targets[@]} -gt 0 ]] || {
  echo "usage: $0 [--cet] <dir-or-library>..." >&2
  exit 2
}

libs=()
for t in "${targets[@]}"; do
  if [[ -d "${t}" ]]; then
    while IFS= read -r -d '' f; do libs+=("${f}"); done < <(
      find "${t}" -maxdepth 1 -type f \( -name '*.so' -o -name '*.so.*' -o -name '*.dylib' \) -print0 | sort -z
    )
  elif [[ -f "${t}" ]]; then
    libs+=("${t}")
  else
    echo "FAIL: ${t} does not exist" >&2
    exit 1
  fi
done
[[ ${#libs[@]} -gt 0 ]] || {
  echo "FAIL: no shared libraries found in ${targets[*]}" >&2
  exit 1
}

errors=0
bad() {
  echo "FAIL: $*" >&2
  errors=$((errors + 1))
}
contains() { grep -Eq -- "$2" <<<"$1"; }

for lib in "${libs[@]}"; do
  name="$(basename "${lib}")"
  case "${name}" in
    *.dylib)
      imports="$(nm -u "${lib}" 2>/dev/null)"
      contains "${imports}" '___stack_chk_fail' || bad "${name}: no stack protector (does not import ___stack_chk_fail)"
      ;;
    *)
      segments="$("${READELF}" -lW "${lib}")"
      dynamic="$("${READELF}" -dW "${lib}")"
      contains "${segments}" 'GNU_RELRO' || bad "${name}: no GNU_RELRO segment (link with -z relro)"
      contains "${dynamic}" '\(FLAGS\).*BIND_NOW|\(FLAGS_1\).*NOW' || bad "${name}: not BIND_NOW (link with -z now)"
      stack="$(grep -E 'GNU_STACK' <<<"${segments}" || true)"
      if [[ -z "${stack}" ]]; then
        bad "${name}: no GNU_STACK segment (executable stack by default; link with -z noexecstack)"
      elif contains "${stack}" 'RWE'; then
        bad "${name}: executable stack (link with -z noexecstack)"
      fi
      symbols="$("${NM}" -D --undefined-only "${lib}" 2>/dev/null || true)"
      contains "${symbols}" '__stack_chk_fail' || bad "${name}: no stack protector (does not import __stack_chk_fail)"
      if [[ ${cet} -eq 1 ]]; then
        notes="$("${READELF}" -nW "${lib}")"
        contains "${notes}" 'x86 feature:.*IBT.*SHSTK' || bad "${name}: no x86 IBT + SHSTK note (-fcf-protection=full)"
      fi
      ;;
  esac
done

if [[ ${errors} -gt 0 ]]; then
  echo "hardening audit: ${errors} problem(s) in ${#libs[@]} librar(ies)" >&2
  exit 1
fi
echo "hardening audit: OK (${#libs[@]} librar(ies))"
