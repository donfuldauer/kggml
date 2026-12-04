#!/usr/bin/env bash
# Zips the four iOS xcframeworks for a GitHub release and writes their SHA256SUMS (issue #235). Shared by release.yml
# (the v<version> release) and snapshot.yml (the rolling snapshot-<version> pre-release), so both attach the same
# files that the README's downloadKggmlXcframeworks helper and Package.swift expect.
#
#   package-xcframeworks.sh [--src <dir>] [--out <dir>]
#     --src  the directory holding <Name>.xcframework (default build/native-ios, where the build-ios-xcframework.sh
#            scripts put them)
#     --out  where <Name>.xcframework.zip and SHA256SUMS are written (default build/release-ios); earlier zips and
#            SHA256SUMS there are replaced, other files are kept
#
# Each zip is made with `ditto -c -k --keepParent` (macOS), which keeps the macOS slice's framework symlinks and
# unpacks to <Name>.xcframework. SHA256SUMS has one `<sha256>  <Name>.xcframework.zip` line per zip.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FRAMEWORKS=(GgmlRuntime KggmlWhisper KggmlLlama KggmlDiffusion)

usage() { sed -n '2,13p' "$0"; }

src="${REPO_ROOT}/build/native-ios"
out="${REPO_ROOT}/build/release-ios"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --src)
      src="${2:?--src needs a directory}"
      shift
      ;;
    --out)
      out="${2:?--out needs a directory}"
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

for fw in "${FRAMEWORKS[@]}"; do
  [[ -d "${src}/${fw}.xcframework" ]] || {
    echo "FAIL: ${src}/${fw}.xcframework is missing (build it with <module>/native/scripts/build-ios-xcframework.sh)" >&2
    exit 1
  }
done
mkdir -p "${out}"
out="$(cd "${out}" && pwd)"
rm -f "${out}"/*.xcframework.zip "${out}/SHA256SUMS"
for fw in "${FRAMEWORKS[@]}"; do
  (cd "${src}" && ditto -c -k --keepParent "${fw}.xcframework" "${out}/${fw}.xcframework.zip")
done
(cd "${out}" && shasum -a 256 -- *.xcframework.zip >SHA256SUMS)
echo "Zipped ${#FRAMEWORKS[@]} xcframeworks into ${out}:"
cat "${out}/SHA256SUMS"
