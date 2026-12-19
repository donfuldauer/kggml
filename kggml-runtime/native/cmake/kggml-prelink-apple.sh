#!/bin/sh
# Prelinks Apple static archives into ONE relocatable object, packed as a single-member archive <out.a> (issue #285):
# the static library an Apple klib of :kggml-runtime (ggml + kggml_runtime) or of an engine (whisper.cpp / llama.cpp
# + libmtmd / stable-diffusion.cpp + the Kggml C ABI) carries. Used by kggml_apple_static_prelink() in
# kggml-common.cmake.
#
# - All members of every input archive are loaded (-force_load), so nothing is dropped.
# - ld64 makes hidden (private extern) symbols local in -r mode: only the default-visibility API (ggml's, the
#   upstream engine's and the Kggml C ABI) stays global, so internal helpers compiled into several engines (e.g.
#   stb_image in libmtmd and stable-diffusion.cpp) cannot clash when one app links them all.
# - One object instead of an archive of many: the final link loads all of it as soon as it needs any of its symbols.
#   Another static copy of ggml next to Kggml then fails the link with duplicate symbols instead of silently mixing
#   members of two ggml versions (README.md, "One ggml per app").
#
# - --exported-symbol <pattern> (repeatable, ld64 wildcards): only the matching symbols stay global, every other
#   definition becomes local, for an archive whose third-party sources have default-visibility API another Kggml
#   archive also defines (:kggml-upscaler and :kggml-diffusion both compile stable-diffusion.cpp, #292).
# - --unexported-symbol <pattern> (repeatable): the matching definitions become local, the rest keep their visibility,
#   e.g. KleidiAI's assembly kernels, global with default visibility in the sources (:kggml-runtime, #412).
#
# Usage: kggml-prelink-apple.sh [--exported-symbol <pattern> | --unexported-symbol <pattern>]... <out.a> <arch>
#        <archive>...
set -eu

exports=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --exported-symbol) flag="-exported_symbol" ;;
    --unexported-symbol) flag="-unexported_symbol" ;;
    *) break ;;
  esac
  if [ "$#" -lt 2 ]; then
    echo "kggml-prelink-apple.sh: $1 needs a pattern" >&2
    exit 2
  fi
  exports="${exports} ${flag} $2"
  shift 2
done
if [ "$#" -lt 3 ]; then
  echo "usage: kggml-prelink-apple.sh [--exported-symbol <pattern> | --unexported-symbol <pattern>]... <out.a> <arch> <archive>..." >&2
  exit 2
fi
out="$1"
arch="$2"
shift 2

tmp="${out}.prelink.o"
rm -f "${out}" "${tmp}"
mkdir -p "$(dirname "${out}")"

loads=""
for archive in "$@"; do
  if [ ! -f "${archive}" ]; then
    echo "kggml-prelink-apple.sh: ${archive} does not exist" >&2
    exit 1
  fi
  loads="${loads} -force_load ${archive}"
done

# The linker needs -platform_version even with -r (Xcode 15+): take platform, minimum OS and SDK from the objects'
# own LC_BUILD_VERSION (macOS, iOS device or iOS simulator, whatever the compiler produced).
platform="$(xcrun otool -l "$1" | awk '
  $1 == "cmd" && $2 == "LC_BUILD_VERSION" { found = 1 }
  found && $1 == "platform" { p = $2 }
  found && $1 == "minos" { m = $2 }
  found && $1 == "sdk" { s = $2; if (s == "n/a") s = m; print p, m, s; exit }')"
if [ -z "${platform}" ]; then
  echo "kggml-prelink-apple.sh: no LC_BUILD_VERSION in $1" >&2
  exit 1
fi
# The --exported-symbol patterns reach ld unexpanded (ld matches them itself): no glob expansion around the call.
set -f
# shellcheck disable=SC2086 # word splitting of ${platform} / ${exports} / ${loads} is intended (no spaces: build tree)
xcrun ld -r -arch "${arch}" -platform_version ${platform} -o "${tmp}" ${exports} ${loads}
set +f
xcrun libtool -static -no_warning_for_no_symbols -o "${out}" "${tmp}"
rm -f "${tmp}"

# One member, and it defines global symbols.
members="$(xcrun ar -t "${out}" | grep -cv '^__\.SYMDEF')"
if [ "${members}" != "1" ]; then
  echo "kggml-prelink-apple.sh: ${out} has ${members} members, expected 1" >&2
  exit 1
fi
if ! nm -gU "${out}" 2>/dev/null | grep -q .; then
  echo "kggml-prelink-apple.sh: ${out} defines no global symbol" >&2
  exit 1
fi
