#!/bin/sh
# Prelinks one CPU static variant (cmake/kggml-cpu-static-variants.cmake): links its archives into a single
# relocatable object in which only the symbols listed in <exports> stay global, then packs that object as <out.a>.
# Every other symbol of the variant's ggml-cpu copy becomes local, so it cannot clash with (or be coalesced into)
# the baseline ggml-cpu or another variant in the final kggml_runtime link.
#
# Usage: kggml-prelink-variant.sh <out.a> <exports> <arch|""> <archive>...
#   Apple:   ld -r -arch <arch> -exported_symbols_list <exports> (ld64 makes the hidden symbols local in -r mode)
#   ELF:     ld -r --force-group-allocation (resolves C++ COMDAT groups inside the variant), then
#            objcopy --keep-global-symbols=<exports>
set -eu

out="$1"
exports="$2"
arch="$3"
shift 3

tmp="${out}.prelink.o"
rm -f "${out}" "${tmp}"

case "$(uname -s)" in
  Darwin)
    loads=""
    for archive in "$@"; do
      loads="${loads} -force_load ${archive}"
    done
    # shellcheck disable=SC2086 # word splitting of ${loads} is intended (paths without spaces: build tree)
    xcrun ld -r -arch "${arch}" -exported_symbols_list "${exports}" -o "${tmp}" ${loads}
    xcrun libtool -static -no_warning_for_no_symbols -o "${out}" "${tmp}"
    ;;
  *)
    ld -r --force-group-allocation -o "${tmp}" --whole-archive "$@" --no-whole-archive
    objcopy --keep-global-symbols="${exports}" "${tmp}"
    ar rcs "${out}" "${tmp}"
    ;;
esac
rm -f "${tmp}"

# Exactly the listed symbols are defined globally (nm: uppercase type letter, not U).
defined="$(nm -g "${out}" 2>/dev/null | awk '$2 ~ /^[A-TV-Z]$/ {print $3}' | sort)"
expected="$(sort "${exports}")"
if [ "${defined}" != "${expected}" ]; then
  echo "kggml-prelink-variant.sh: ${out} exports" >&2
  echo "${defined}" >&2
  echo "expected" >&2
  echo "${expected}" >&2
  exit 1
fi
