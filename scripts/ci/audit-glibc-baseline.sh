#!/usr/bin/env bash
# Fails when a Linux native library Kggml ships in its JVM jars needs a newer system than the documented baseline
# (issue #329; README, "Platform support"): glibc 2.35 and the libstdc++ of GCC 12 (GLIBCXX_3.4.30, CXXABI_1.3.13), i.e.
# Ubuntu 22.04 / Debian 12 or newer. Reads each ELF file's version references (readelf -V) and reports every
# GLIBC_ / GLIBCXX_ / CXXABI_ version above the baseline, with the symbols that need it.
# Called by scripts/ci/build-linux-baseline.sh on the release natives (desktop-natives.yml, ci.yml).
#
# Usage: scripts/ci/audit-glibc-baseline.sh [--glibc <x.y>] [--glibcxx <x.y.z>] [--cxxabi <x.y.z>] <dir-or-library>...
#   A directory is audited for every *.so / *.so.* file in it (not recursive). READELF selects readelf.
set -euo pipefail

READELF="${READELF:-readelf}"
max_glibc="2.35"
max_glibcxx="3.4.30"
max_cxxabi="1.3.13"
targets=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --glibc)
      max_glibc="${2:?--glibc needs a version}"
      shift
      ;;
    --glibcxx)
      max_glibcxx="${2:?--glibcxx needs a version}"
      shift
      ;;
    --cxxabi)
      max_cxxabi="${2:?--cxxabi needs a version}"
      shift
      ;;
    -h | --help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    -*)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
    *) targets+=("$1") ;;
  esac
  shift
done
[[ ${#targets[@]} -gt 0 ]] || {
  echo "usage: $0 [--glibc <x.y>] [--glibcxx <x.y.z>] [--cxxabi <x.y.z>] <dir-or-library>..." >&2
  exit 2
}

libs=()
for t in "${targets[@]}"; do
  if [[ -d "${t}" ]]; then
    while IFS= read -r -d '' f; do libs+=("${f}"); done < <(
      find "${t}" -maxdepth 1 -type f \( -name '*.so' -o -name '*.so.*' \) -print0 | sort -z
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

# 0 when version $1 is above version $2 (numeric, component by component).
above() { [[ "$1" != "$2" && "$(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -n 1)" == "$1" ]]; }

errors=0
newest_glibc="0"
for lib in "${libs[@]}"; do
  name="$(basename "${lib}")"
  header="$("${READELF}" -hW "${lib}" 2>/dev/null)" || {
    echo "FAIL: ${name}: not an ELF file" >&2
    errors=$((errors + 1))
    continue
  }
  grep -q 'Type:.*DYN' <<<"${header}" || {
    echo "FAIL: ${name}: not an ELF shared library" >&2
    errors=$((errors + 1))
    continue
  }
  # Version references (.gnu.version_r): "  0x0010:   Name: GLIBC_2.34  Flags: none  Version: 3".
  versions="$("${READELF}" -VW "${lib}" | sed -n 's/.*Name: \(GLIBC_[0-9.]*\|GLIBCXX_[0-9.]*\|CXXABI_[0-9.]*\) .*/\1/p' \
    | sort -u)"
  for v in ${versions}; do
    number="${v#*_}"
    case "${v}" in
      GLIBC_*) max="${max_glibc}" ;;
      GLIBCXX_*) max="${max_glibcxx}" ;;
      CXXABI_*) max="${max_cxxabi}" ;;
    esac
    if [[ "${v}" == GLIBC_* ]] && above "${number}" "${newest_glibc}"; then newest_glibc="${number}"; fi
    if above "${number}" "${max}"; then
      symbols="$("${READELF}" --dyn-syms -W "${lib}" | awk -v v="${v}" '{ n = split($8, a, "@"); if (n > 1 && a[n] == v) print a[1] }' \
        | sort -u | awk 'NR <= 5' | paste -sd ' ' -)"
      echo "FAIL: ${name} needs ${v} (baseline ${v%%_*} ${max})${symbols:+: ${symbols}}" >&2
      errors=$((errors + 1))
    fi
  done
done

if [[ ${errors} -gt 0 ]]; then
  echo "glibc baseline audit: ${errors} problem(s) in ${#libs[@]} librar(ies)" >&2
  exit 1
fi
echo "glibc baseline audit: OK (${#libs[@]} librar(ies); newest GLIBC_${newest_glibc}, baseline glibc ${max_glibc}," \
  "GLIBCXX ${max_glibcxx}, CXXABI ${max_cxxabi})"
