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
#
# It also fails when a PinnedArray is still in scope (from its declaration to the closing brace of the block that
# declares it) at a call to a native inference / loading entry point (INFERENCE_CALLS below): on ART a held critical
# region blocks garbage collection for the whole process, so inference must work on a native copy of its input (#218).
# This is a lexical check of direct calls to those entry points in the same scope as the pin: inference reached
# through a helper function, and braces inside multi-line raw string literals, are left to review.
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

# C ABI entry points that run long, unbounded native work (inference, image / audio preprocessing, model loading, the
# one-shot PCM conversion of a whole recording).
INFERENCE_CALLS='kggml_pcm_convert|kggml_whisper_(pcm_to_whisper|transcribe[a-z_]*|init_from_file|detect_language|vad_(probabilities|detect_speech|init_from_file))|kggml_llama_(decode|decode_batch|embed_batch|mtmd_(tokenize[a-z_]*|eval[a-z_]*)|model_load|context_create|state_load|lora_load|speculative_(sync|step))|kggml_diffusion_(generate|context_create)|kggml_upscaler_(upscale|create)|kggml_transcribe_(run|init_from_file|stream_(begin|feed|finalize))'

status=0
for f in "${files[@]}"; do
  case "$f" in *.c | *.cc | *.cpp | *.cxx | *.h | *.hh | *.hpp) ;; *) continue ;; esac
  # awk: strips // line comments and /* */ block comments, tracks the helper markers, and prints
  # "<line>:<problem>" for every critical-region call outside a helper block and for unbalanced markers.
  out="$(awk -v calls="${INFERENCE_CALLS}" '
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
      if (inside) next
      # Scope tracking: string / char literals are blanked so their braces do not count; a PinnedArray stays live
      # while the brace depth is >= the depth of its declaration (a stack, for nested scopes).
      gsub(/"([^"\\]|\\.)*"/, "\"\"", code); gsub("\047([^\047\\\\]|\\\\.)*\047", "0", code)
      if (code ~ /^[[:space:]]*using[[:space:]]/) next
      rest = code
      while (length(rest) > 0) {
        # A PinnedArray reference / pointer (a parameter, say) owns no pin; `PinnedArray x(...)`, `PinnedArray>` (in a
        # container of pins) and the like do.
        pp = match(rest, /(^|[^A-Za-z0-9_])PinnedArray([[:space:]]*[^[:space:]&*A-Za-z0-9_]|[[:space:]]+[A-Za-z_]|$)/)
        ppos = pp ? pp + (substr(rest, pp, 1) == "P" ? 0 : 1) : 0
        # A call: the name, then `(` on the same line or the name ending the line (`(` on the next one).
        cp = match(rest, "(^|[^A-Za-z0-9_])(" calls ")[[:space:]]*(\\(|$)"); cpos = cp ? cp + (substr(rest, cp, 1) == "k" ? 0 : 1) : 0
        ob = index(rest, "{"); cb = index(rest, "}")
        next_pos = 0; kind = ""
        if (ppos && (!next_pos || ppos < next_pos)) { next_pos = ppos; kind = "pin" }
        if (cpos && (!next_pos || cpos < next_pos)) { next_pos = cpos; kind = "call" }
        if (ob && (!next_pos || ob < next_pos)) { next_pos = ob; kind = "open" }
        if (cb && (!next_pos || cb < next_pos)) { next_pos = cb; kind = "close" }
        if (!next_pos) break
        if (kind == "open") { depth++; rest = substr(rest, next_pos + 1); continue }
        if (kind == "close") {
          depth--
          while (npins > 0 && pins[npins] > depth) npins--
          rest = substr(rest, next_pos + 1); continue
        }
        if (kind == "pin") { pins[++npins] = depth; rest = substr(rest, next_pos + length("PinnedArray")); continue }
        name = substr(rest, next_pos); sub(/[[:space:]]*(\(.*)?$/, "", name)
        if (npins > 0) report("inference call " name "() while a PinnedArray (JNI critical region) is in scope: " $0)
        rest = substr(rest, next_pos + length(name))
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
  echo "Get/Release*Critical calls (no JNI calls and no callbacks into Java while a pin is alive), and never hold" >&2
  echo "a pin across inference: copy the input with Get<Type>ArrayRegion first (#218)." >&2
  exit 1
fi
echo "check-jni-critical: OK (${#files[@]} file(s) under kggml-*/native/{jni,shared}/)"
