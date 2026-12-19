#!/usr/bin/env bash
# Runs clang-tidy (root .clang-tidy, warnings are errors) on the first-party C/C++ of every native module (issue #139):
# the tracked kggml-*/native/src/*.cpp and kggml-*/native/jni/*.cpp files, never the vendored third_party/ sources,
# tests/ or the data-only translation units (DATA_ONLY_RE below, #484). Each file is analysed with the compile flags of
# its module's host build (compile_commands.json, #137); a missing host build is built first with --skip-ctest. Fails
# on any finding, and on a first-party source that is not in its module's compilation database (so a new file cannot
# silently escape the check).
# Shared by CI (.github/workflows/ci.yml, Linux job) and ./scripts/ci-local.sh (step `native`).
#
# Usage: scripts/ci/clang-tidy.sh [<module> ...]   (default: every module with first-party sources; e.g. kggml-whisper)
# Env:   CLANG_TIDY=<binary>  (default: clang-tidy on PATH, else the newest clang-tidy-<N>)
#        KGGML_TIDY_JOBS=<n>  parallel clang-tidy processes (default: CPU count)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

tidy="${CLANG_TIDY:-}"
if [[ -z "${tidy}" ]]; then
  if command -v clang-tidy >/dev/null 2>&1; then
    tidy=clang-tidy
  else
    tidy="$(compgen -c clang-tidy- 2>/dev/null | grep -E '^clang-tidy-[0-9]+$' | sort -t- -k3 -n | tail -1 || true)"
  fi
fi
if [[ -z "${tidy}" ]] || ! command -v "${tidy}" >/dev/null 2>&1; then
  echo "clang-tidy.sh: clang-tidy not found (install it with scripts/ci/setup/linux.sh --clang-tidy, or set CLANG_TIDY)" >&2
  exit 1
fi
jobs="${KGGML_TIDY_JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"
echo "clang-tidy.sh: $("${tidy}" --version | grep -i version | head -1)"

# build_dir <module>: the host build directory of each module's build-host.sh.
build_dir() {
  case "$1" in
    kggml-runtime) echo "build/native" ;;
    kggml-whisper) echo "build/native-whisper" ;;
    kggml-llama) echo "build/native-llama" ;;
    kggml-diffusion) echo "build/native-diffusion" ;;
    kggml-upscaler) echo "build/native-upscaler" ;;
    kggml-transcribe) echo "build/native-transcribe" ;;
    *) return 1 ;;
  esac
}

modules=("$@")
if [[ ${#modules[@]} -eq 0 ]]; then
  while IFS= read -r m; do modules+=("$m"); done < <(
    git ls-files -- 'kggml-*/native/src/*.cpp' 'kggml-*/native/jni/*.cpp' | cut -d/ -f1 | sort -u
  )
fi

# Data-only translation units (#484), left out like third_party/: each holds one of stable-diffusion.cpp's generated
# tokenizer vocabularies (tokenizers/vocab/*.hpp, 10-56 MB of byte-array initializers) behind a single accessor, so
# there is nothing to analyse, while parsing the arrays took clang-tidy minutes per file and pushed the CI step past
# its timeout. vocab_registry.cpp, the logic around the embedded CLIP data, stays analysed. Keep logic out of these
# files; a new data-only file is added here by its exact path.
DATA_ONLY_RE='^kggml-diffusion/native/src/(vocab_clip_data|vocab_addon/kggml_diffusion_vocab_(t5|umt5|qwen|mistral))\.cpp$'

status=0
for module in "${modules[@]}"; do
  if ! dir="$(build_dir "${module}")"; then
    echo "clang-tidy.sh: no host build known for ${module}" >&2
    exit 2
  fi
  files=()
  skipped=()
  while IFS= read -r f; do
    if [[ "$f" =~ ${DATA_ONLY_RE} ]]; then
      skipped+=("$f")
    else
      files+=("$f")
    fi
  done < <(
    git ls-files -- "${module}/native/src/*.cpp" "${module}/native/jni/*.cpp" | grep -v '/third_party/' || true
  )
  if [[ ${#skipped[@]} -gt 0 ]]; then
    echo "==> ${module}: skipping ${#skipped[@]} data-only file(s) (no logic to analyse, #484)"
    printf '  %s\n' "${skipped[@]}"
  fi
  [[ ${#files[@]} -gt 0 ]] || {
    echo "clang-tidy.sh: ${module}: no first-party sources"
    continue
  }

  if [[ ! -f "${dir}/compile_commands.json" ]]; then
    echo "==> ${module}: ${dir}/compile_commands.json missing, building the host library first"
    "./${module}/native/scripts/build-host.sh" --skip-ctest
  fi
  # Every first-party source must be in the compilation database (else clang-tidy would guess its flags).
  missing="$(
    python3 - "${dir}/compile_commands.json" "${REPO_ROOT}" "${files[@]}" <<'PY'
import json, os, sys
db, root, files = sys.argv[1], sys.argv[2], sys.argv[3:]
known = {os.path.realpath(os.path.join(e.get("directory", ""), e["file"])) for e in json.load(open(db))}
print("\n".join(f for f in files if os.path.realpath(os.path.join(root, f)) not in known))
PY
  )"
  if [[ -n "${missing}" ]]; then
    echo "clang-tidy.sh: ${module}: not in ${dir}/compile_commands.json (not built on this host?):" >&2
    # shellcheck disable=SC2001 # indents every line; ${var//} cannot anchor at each line start
    echo "${missing}" | sed 's/^/  /' >&2
    status=1
    continue
  fi

  echo "==> ${module}: clang-tidy on ${#files[@]} first-party file(s) with ${dir}/compile_commands.json"
  printf '  %s\n' "${files[@]}"
  if ! printf '%s\0' "${files[@]}" \
    | xargs -0 -n 1 -P "${jobs}" "${tidy}" -p "${dir}" --quiet --use-color=false; then
    echo "clang-tidy.sh: ${module}: FAILED (findings above)" >&2
    status=1
  fi
done

if [[ ${status} -ne 0 ]]; then
  echo "clang-tidy.sh: FAILED. Fix the findings; use // NOLINT(<check>): <reason> only for true false positives." >&2
  exit 1
fi
echo "clang-tidy.sh: OK (${modules[*]})"
