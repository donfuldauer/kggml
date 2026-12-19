#!/usr/bin/env bash
# Builds the :kggml-runtime native layer and the engines (whisper, llama, diffusion, upscaler, transcribe) with
# sanitizers and runs their CTest suites (issue #138):
#   asan  AddressSanitizer + UndefinedBehaviorSanitizer (+ LeakSanitizer on Linux) -> build/native{,-<engine>}-asan
#   tsan  ThreadSanitizer                                                          -> build/native{,-<engine>}-tsan
#   fuzz  libFuzzer targets of the whisper PCM path and VAD splice (kggml-whisper/native/tests/fuzz: fuzz_resampler,
#         fuzz_pcm, fuzz_vad_splice, #302) built
#         with -fsanitize=fuzzer,address,undefined (KGGML_FUZZ=ON) into build/native-whisper-fuzz, each run for
#         KGGML_FUZZ_SECONDS (default 60) from a generated seed corpus (issue #151). Needs Clang with libFuzzer
#         (KGGML_FUZZ_CXX, else clang++; Linux: scripts/ci/setup/linux.sh --fuzz; macOS: Homebrew llvm). Crashing
#         inputs land in build/native-whisper-fuzz/artifacts/. Then the kggml-llama targets (kggml-llama/native/tests/fuzz:
#         fuzz_llama_grammar, fuzz_llama_state, fuzz_llama_image, issue #204; fuzz_llama_chat_template, issue #289;
#         fuzz_llama_sampler, issue #298; fuzz_llama_lora, issue #296; fuzz_llama_audio, issue #297),
#         which drive the real library on the generated tiny model: a Clang ASan + UBSan runtime in
#         build/native-fuzz, then kggml-llama with KGGML_LLAMA_FUZZ=ON in build/native-llama-fuzz (crashing inputs
#         in build/native-llama-fuzz/artifacts/).
#   all   asan, tsan, then fuzz; a failing run does not stop the next one (the exit code reports all of them)
# The regular build trees (build/native, build/native-<engine>) are never touched. Runtime options come from
# scripts/ci/sanitizers/env.sh, suppressions from scripts/ci/sanitizers/*.supp (upstream code only, each one commented).
# Linux x86_64 and macOS arm64 hosts with Clang or GCC; Windows is out of scope.
# Shared by ./scripts/ci-local.sh (step `sanitizers`, only with --only) and the nightly / ci:full `sanitizers` job of
# .github/workflows/ci.yml.
#
# Usage: scripts/ci/native-sanitizers.sh [asan|tsan|fuzz|all] [--clean]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

mode="all"
clean=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    asan | tsan | fuzz | all) mode="$1" ;;
    --clean) clean=(--clean) ;;
    -h | --help)
      sed -n '2,22p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1 (usage: $0 [asan|tsan|fuzz|all] [--clean])" >&2
      exit 2
      ;;
  esac
  shift
done

case "$(uname -s)/$(uname -m)" in
  Linux/x86_64 | Darwin/arm64) ;;
  *)
    echo "native-sanitizers: unsupported host $(uname -s)/$(uname -m) (Linux x86_64 or macOS arm64)" >&2
    exit 2
    ;;
esac

kinds=("${mode}")
[[ "${mode}" == all ]] && kinds=(asan tsan fuzz)

# Builds the whisper PCM fuzz targets and runs each for KGGML_FUZZ_SECONDS from the generated seeds plus the corpus
# kept from earlier runs (build/native-whisper-fuzz/corpus/<target>).
run_fuzz() {
  local cxx="${KGGML_FUZZ_CXX:-clang++}"
  local seconds="${KGGML_FUZZ_SECONDS:-60}"
  local dir="${REPO_ROOT}/build/native-whisper-fuzz"
  if ! command -v "${cxx}" >/dev/null 2>&1; then
    echo "native-sanitizers: fuzz needs Clang with libFuzzer (${cxx} not found; set KGGML_FUZZ_CXX)" >&2
    return 1
  fi
  [[ ${#clean[@]} -eq 0 ]] || rm -rf "${dir}"
  local generator=()
  command -v ninja >/dev/null 2>&1 && generator=(-G Ninja)
  cmake -S kggml-whisper/native/tests/fuzz -B "${dir}" ${generator[@]+"${generator[@]}"} \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER="${cxx}" -DKGGML_FUZZ=ON || return 1
  cmake --build "${dir}" --config RelWithDebInfo || return 1
  rm -rf "${dir}/seeds"
  "${dir}/kggml_whisper_fuzz_corpus" "${dir}/seeds" || return 1
  # shellcheck source=sanitizers/env.sh
  source "${REPO_ROOT}/scripts/ci/sanitizers/env.sh"
  kggml_sanitizer_env asan
  mkdir -p "${dir}/artifacts"
  local target status=0
  for target in resampler pcm vad_splice; do
    mkdir -p "${dir}/corpus/${target}"
    echo "==> [fuzz] fuzz_${target} for ${seconds} s"
    "${dir}/fuzz_${target}" -max_total_time="${seconds}" -timeout=10 -rss_limit_mb=4096 -print_final_stats=1 \
      -artifact_prefix="${dir}/artifacts/${target}-" "${dir}/corpus/${target}" "${dir}/seeds/${target}" \
      || {
        echo "native-sanitizers: fuzz_${target} found a failing input (${dir}/artifacts/)" >&2
        status=1
      }
  done
  return "${status}"
}

# Builds a Clang ASan + UBSan runtime and kggml-llama with KGGML_LLAMA_FUZZ=ON, then runs each llama fuzz target for
# KGGML_FUZZ_SECONDS from its generated seeds plus the corpus kept from earlier runs.
run_fuzz_llama() {
  local cxx="${KGGML_FUZZ_CXX:-clang++}"
  local cc="${KGGML_FUZZ_CC:-${cxx/%clang++/clang}}"
  local seconds="${KGGML_FUZZ_SECONDS:-60}"
  local runtime="${REPO_ROOT}/build/native-fuzz"
  local dir="${REPO_ROOT}/build/native-llama-fuzz"
  local preset=linux-x64-asan
  [[ "$(uname -s)" == Darwin ]] && preset=macos-arm64-asan
  [[ ${#clean[@]} -eq 0 ]] || rm -rf "${runtime}" "${dir}"
  local compilers=(-DCMAKE_C_COMPILER="${cc}" -DCMAKE_CXX_COMPILER="${cxx}")
  cmake -S kggml-runtime/native --preset "${preset}" -B "${runtime}" "${compilers[@]}" \
    -DKGGML_RUNTIME_BUILD_TESTS=OFF || return 1
  cmake --build "${runtime}" || return 1
  cmake -S kggml-llama/native --preset "${preset}" -B "${dir}" "${compilers[@]}" -Dkggml-runtime_DIR="${runtime}" \
    -DKGGML_LLAMA_FUZZ=ON || return 1
  cmake --build "${dir}" --target kggml_llama_fuzz_corpus fuzz_llama_grammar fuzz_llama_state fuzz_llama_image \
    fuzz_llama_audio fuzz_llama_chat_template fuzz_llama_sampler fuzz_llama_lora || return 1
  # shellcheck source=sanitizers/env.sh
  source "${REPO_ROOT}/scripts/ci/sanitizers/env.sh"
  kggml_sanitizer_env asan
  # The targets keep one model / context for every input, by design; leak checks belong to the asan CTest run.
  export ASAN_OPTIONS="${ASAN_OPTIONS:+${ASAN_OPTIONS}:}detect_leaks=0"
  local bin="${dir}/bin"
  rm -rf "${dir}/seeds"
  "${bin}/kggml_llama_fuzz_corpus" "${dir}/seeds" || return 1
  mkdir -p "${dir}/artifacts"
  local target status=0
  # Fork mode: a timeout or out-of-memory input is saved (artifacts/<target>-timeout-* / -oom-*) and reported, and
  # fuzzing continues. Those are upstream llama.cpp resource limits (e.g. nested GBNF repetitions such as `.++++`
  # grow the grammar stacks exponentially), not memory-safety bugs; a crash, a sanitizer report or a violated
  # invariant still fails the run.
  # libFuzzer's fork mode exits with the code of its last job even when that job's timeout / OOM was ignored
  # (-timeout_exitcode, 70; OOM: 71), so those two codes pass when that target saved a matching artifact.
  local rc
  for target in grammar state image audio chat_template sampler lora; do
    mkdir -p "${dir}/corpus/${target}"
    echo "==> [fuzz] fuzz_llama_${target} for ${seconds} s"
    rc=0
    "${bin}/fuzz_llama_${target}" -fork=1 -ignore_timeouts=1 -ignore_ooms=1 -max_total_time="${seconds}" -timeout=10 \
      -timeout_exitcode=70 -rss_limit_mb=4096 -print_final_stats=1 -artifact_prefix="${dir}/artifacts/${target}-" \
      "${dir}/corpus/${target}" "${dir}/seeds/${target}" || rc=$?
    if [[ ${rc} -eq 70 ]] && compgen -G "${dir}/artifacts/${target}-timeout-*" >/dev/null; then
      rc=0
    elif [[ ${rc} -eq 71 ]] && compgen -G "${dir}/artifacts/${target}-oom-*" >/dev/null; then
      rc=0
    fi
    if [[ ${rc} -ne 0 ]]; then
      echo "native-sanitizers: fuzz_llama_${target} found a failing input (exit ${rc}; ${dir}/artifacts/)" >&2
      status=1
    fi
  done
  local resource
  for resource in "${dir}"/artifacts/*-timeout-* "${dir}"/artifacts/*-oom-*; do
    [[ -e "${resource}" ]] || continue
    echo "native-sanitizers: warning: resource limit (not failing): ${resource#"${REPO_ROOT}/"}" >&2
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
      echo "- llama fuzz resource limit (not failing): \`${resource##*/}\`" >>"${GITHUB_STEP_SUMMARY}"
    fi
  done
  return "${status}"
}

failed=()
for kind in "${kinds[@]}"; do
  if [[ "${kind}" == fuzz ]]; then
    echo "==> [fuzz] :kggml-whisper PCM fuzz targets"
    run_fuzz || failed+=("fuzz:whisper-pcm")
    echo "==> [fuzz] :kggml-llama grammar / state / image / audio / chat template / sampler fuzz targets"
    (run_fuzz_llama) || failed+=("fuzz:llama")
    continue
  fi
  echo "==> [${kind}] :kggml-runtime"
  if ! ./kggml-runtime/native/scripts/build-host.sh --sanitize="${kind}" ${clean[@]+"${clean[@]}"}; then
    failed+=("${kind}:runtime")
    continue # the engines link this runtime
  fi
  for engine in whisper llama diffusion upscaler transcribe; do
    echo "==> [${kind}] :kggml-${engine}"
    ./kggml-${engine}/native/scripts/build-host.sh --sanitize="${kind}" ${clean[@]+"${clean[@]}"} \
      || failed+=("${kind}:${engine}")
  done
done

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "native-sanitizers: FAILED: ${failed[*]}" >&2
  exit 1
fi
echo "native-sanitizers: ${kinds[*]} passed"
