#!/bin/sh
# Prelinks one CPU static variant (cmake/kggml-cpu-static-variants.cmake): links its archives into a single
# relocatable object in which only the symbols listed in <exports> stay global, then packs that object as <out.a>.
# Every other symbol of the variant's ggml-cpu copy becomes local, so it cannot clash with (or be coalesced into)
# the baseline ggml-cpu or another variant in the final kggml_runtime link.
#
# Usage: kggml-prelink-variant.sh <out.a> <exports> <arch|""> <archive>...
#   Apple:   ld -r -arch <arch> -platform_version <from the objects> -exported_symbols_list <exports> (ld64 makes the
#            hidden symbols local in -r mode)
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
    # The linker needs -platform_version even with -r (Xcode 15+): take platform, minimum OS and SDK from the
    # objects' own LC_BUILD_VERSION (macOS, iOS device or iOS simulator, whatever the compiler produced).
    platform="$(xcrun otool -l "$1" | awk '
      $1 == "cmd" && $2 == "LC_BUILD_VERSION" { found = 1 }
      found && $1 == "platform" { p = $2 }
      found && $1 == "minos" { m = $2 }
      found && $1 == "sdk" { s = $2; if (s == "n/a") s = m; print p, m, s; exit }')"
    if [ -z "${platform}" ]; then
      echo "kggml-prelink-variant.sh: no LC_BUILD_VERSION in $1" >&2
      exit 1
    fi
    # shellcheck disable=SC2086 # word splitting of ${platform} / ${loads} is intended (no spaces: build tree)
    # Common symbols would stay global here: the variants are compiled with -fno-common (Xcode's ld has no -d), and
    # the export check below fails the build if one slips through.
    xcrun ld -r -arch "${arch}" -platform_version ${platform} -exported_symbols_list "${exports}" -o "${tmp}" ${loads}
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
