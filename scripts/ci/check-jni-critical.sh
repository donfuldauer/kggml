#!/usr/bin/env bash
# Keeps JNI critical regions inside the RAII pin helper (issue #139, AGENTS.md rule 2.4).
#
# GetPrimitiveArrayCritical / GetStringCritical (and their Release* twins) may appear in first-party JNI code
# (kggml-*/native/jni/** and the shared native headers kggml-*/native/shared/**) only between the marker comments
#     // kggml:jni-critical-helper begin
#     // kggml:jni-critical-helper end
# that wrap the RAII helper (kggml::jni::PinnedArray in kggml-runtime/native/shared/include/kggml/jni_pinned_array.hpp,
# #146), which releases the pin on every path, including exceptions. While a
# critical region is held the JNI spec forbids any other JNI call, any blocking and any callback into Java; clang-tidy
# cannot see that, so this check makes sure nobody opens a region by hand outside the reviewed helper.
# Comments are ignored (a comment may name the functions). Shared by CI (.github/workflows/ci.yml) and
# ./scripts/ci-local.sh; tested by scripts/tests/test-check-jni-critical.sh.
#
# Usage: scripts/ci/check-jni-critical.sh [<root>]   (default: the repository root; files from `git ls-files` when
#                                                     <root> is a git work tree, else from `find`)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
root="${1:-${REPO_ROOT}}"
cd "${root}"

files=()
if git rev-parse --is-inside-work-tree >/dev/null 2>&1 && [[ "$(git rev-parse --show-toplevel)" == "$(pwd -P)" ]]; then
  while IFS= read -r f; do [[ -f "$f" ]] && files+=("$f"); done < <(git ls-files -- 'kggml-*/native/jni/*' 'kggml-*/native/shared/*')
else
  while IFS= read -r f; do files+=("${f#./}"); done < <(find . \( -path './kggml-*/native/jni/*' -o -path './kggml-*/native/shared/*' \) -type f | sort)
fi

if [[ ${#files[@]} -eq 0 ]]; then
  echo "check-jni-critical: no files under kggml-*/native/{jni,shared}/ in ${root}" >&2
  exit 1
fi

status=0
for f in "${files[@]}"; do
  case "$f" in *.c | *.cc | *.cpp | *.cxx | *.h | *.hh | *.hpp) ;; *) continue ;; esac
  # awk: strips // line comments and /* */ block comments, tracks the helper markers, and prints
  # "<line>:<problem>" for every critical-region call outside a helper block and for unbalanced markers.
  out="$(awk '
    function report(msg) { printf "%d:%s\n", FNR, msg }
    {
      line = $0
      if (line ~ /\/\/[[:space:]]*kggml:jni-critical-helper[[:space:]]+begin/) {
        if (inside) report("nested kggml:jni-critical-helper begin")
        inside = 1; next
      }
      if (line ~ /\/\/[[:space:]]*kggml:jni-critical-helper[[:space:]]+end/) {
        if (!inside) report("kggml:jni-critical-helper end without begin")
        inside = 0; next
      }
      code = ""
      while (length(line) > 0) {
        if (in_block) {
          p = index(line, "*/")
          if (p == 0) { line = ""; break }
          line = substr(line, p + 2); in_block = 0; continue
        }
        pb = index(line, "/*"); pl = index(line, "//")
        if (pl > 0 && (pb == 0 || pl < pb)) { code = code substr(line, 1, pl - 1); line = ""; break }
        if (pb > 0) { code = code substr(line, 1, pb - 1); line = substr(line, pb + 2); in_block = 1; continue }
        code = code line; line = ""
      }
      if (!inside && code ~ /(Get|Release)(PrimitiveArray|String)Critical/) {
        report("JNI critical-region call outside the kggml:jni-critical-helper block: " $0)
      }
    }
    END { if (inside) printf "%d:%s\n", FNR, "kggml:jni-critical-helper begin without end" }
  ' "$f")"
  if [[ -n "${out}" ]]; then
    while IFS= read -r l; do echo "${f}:${l}" >&2; done <<<"${out}"
    status=1
  fi
done

if [[ ${status} -ne 0 ]]; then
  echo "check-jni-critical: FAILED. Pin Java arrays with the RAII kggml::jni::PinnedArray helper instead of raw" >&2
  echo "Get/Release*Critical calls (no JNI calls and no callbacks into Java while a pin is alive)." >&2
  exit 1
fi
echo "check-jni-critical: OK (${#files[@]} file(s) under kggml-*/native/{jni,shared}/)"
