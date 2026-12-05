#!/usr/bin/env bash
# Runs the :kggml-benchmark suite on Apple platforms (macOS host only) and collects the reports:
#   ios   the iOS simulator (iosSimulatorArm64Test), after building GgmlRuntime / KggmlWhisper / KggmlLlama
#         .xcframework when missing
#   jvm   the JVM desktop on this Mac (Metal + Accelerate host builds), the same harness through JNI
#
# Usage: scripts/bench/run-apple-benchmark.sh [ios|jvm|all] [--suite smoke|standard|full] [--models id,id] [--out DIR]
# Output (default build/benchmark-apple): <target>.log, reports/*.json, summary.md.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

target="all"
suite="smoke"
models=""
out="${REPO_ROOT}/build/benchmark-apple"
while [[ $# -gt 0 ]]; do
  case "$1" in
    ios | jvm | all) target="$1" ;;
    --suite)
      suite="${2:?--suite needs a value}"
      shift
      ;;
    --models)
      [[ $# -ge 2 ]] || {
        echo "--models needs a value (may be empty)" >&2
        exit 2
      }
      models="$2"
      shift
      ;;
    --out)
      out="${2:?--out needs a value}"
      shift
      ;;
    -h | --help)
      sed -n '2,9p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

[[ "$(uname -s)" == Darwin ]] || {
  echo "run-apple-benchmark.sh needs a macOS host" >&2
  exit 2
}
mkdir -p "${out}"
gradle_args=(--console=plain -Pkggml.benchmark=true "-Pkggml.benchmark.suite=${suite}")
if [[ -n "${models}" ]]; then gradle_args+=("-Pkggml.benchmark.models=${models}"); fi

# In CI every Gradle call goes through the deprecation gate (scripts/ci/gradle-strict.sh); local runs stay lenient.
gradle=(./gradlew)
if [[ "${CI:-}" == true ]]; then gradle=(./scripts/ci/gradle-strict.sh); fi

rc=0
# The JVM run goes first: it downloads and verifies the models into build/benchmark-cache, which the iOS simulator
# test then reads (the simulator on GitHub's runners rejects huggingface.co's certificate).
if [[ "${target}" == jvm || "${target}" == all ]]; then
  ./kggml-runtime/native/scripts/build-host.sh --no-tests
  ./kggml-whisper/native/scripts/build-host.sh --no-tests
  ./kggml-llama/native/scripts/build-host.sh --no-tests
  "${gradle[@]}" "${gradle_args[@]}" :kggml-benchmark:jvmTest --tests '*JvmBenchmarkTest' 2>&1 | tee "${out}/jvm.log" || rc=1
fi

if [[ "${target}" == ios || "${target}" == all ]]; then
  # module:xcframework pairs (bash 3.2 on macOS: no associative arrays, no `case` inside `$(...)`).
  for pair in runtime:GgmlRuntime whisper:KggmlWhisper llama:KggmlLlama; do
    module="${pair%%:*}"
    name="${pair#*:}"
    if [[ ! -d "build/native-ios/${name}.xcframework" ]]; then
      "./kggml-${module}/native/scripts/build-ios-xcframework.sh"
    fi
  done
  "${gradle[@]}" "${gradle_args[@]}" :kggml-benchmark:iosSimulatorArm64Test \
    "-Pkggml.benchmark.iosCacheDir=${REPO_ROOT}/build/benchmark-cache" 2>&1 | tee "${out}/ios.log" || rc=1
fi
python3 "${REPO_ROOT}/scripts/bench/collect_results.py" --out "${out}/reports" --summary "${out}/summary.md" "${out}"/*.log || rc=1
if [[ -n "${GITHUB_STEP_SUMMARY:-}" && -f "${out}/summary.md" ]]; then cat "${out}/summary.md" >>"${GITHUB_STEP_SUMMARY}"; fi
exit "${rc}"
