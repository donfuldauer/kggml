#!/usr/bin/env bash
# Runs the same checks as the Linux PR CI jobs locally, so they pass before anything is pushed.
#
# Mirrors:
#   .github/workflows/repo-hygiene.yml    -> agent parity, CI-waiter test, hosted-runner audit, release-audit test,
#                                            license/NOTICE/fixture audit, docs audit (links, README snippets,
#                                            coordinates, KDoc), clang-format, ShellCheck + shfmt, actionlint +
#                                            zizmor (workflows), changelog fragment check, Gradle wrapper
#                                            checksums, gitleaks,
#                                            full-history audit
#   .github/workflows/ci.yml (Ubuntu)     -> Kotlin lint (ktlint via Spotless + Detekt, scripts/ci/lint.sh),
#                                            ggml + whisper.cpp + llama.cpp + stable-diffusion.cpp pins, host build +
#                                            CTest (runtime, whisper, llama, diffusion, upscaler, transcribe), linkage audits,
#                                            clang-tidy on first-party C++ + JNI critical-region check,
#                                            :kggml-runtime + :kggml-whisper + :kggml-llama + :kggml-diffusion
#                                            jvmTest,
#                                            Android cross-compile + audits, standalone sample checks (incl.
#                                            verifyMinimalDependencies), :docs-snippets compile (README code
#                                            against the published artifacts), Maven Central release dry-run
#                                            (signed staging + audit; iOS components only on macOS), `./gradlew
#                                            check` + BOM consumer resolution + the sample assemble tasks,
#                                            then the Linux desktop natives in the glibc-baseline container
#                                            + glibc audit (`baseline`, Docker on Linux x86_64)
# The macOS/iOS job (ci.yml macOS) cannot run on a Linux host;
# on a macOS host the host build, CTest, linkage audit and jvmTest steps below cover the macOS job.
#
# What runs is decided like on a PR: scripts/ci/classify_changes.py (the classifier of ci.yml and repo-hygiene.yml)
# classifies every file that differs from the merge base with origin/main (commits, staged, unstaged and untracked
# changes), and each step or hygiene sub-check runs only when the matching CI job/step would. No origin/main means
# everything runs. Steps CI does not run on a PR (coverage aside, which ci.yml runs after `check`) are opt-in.
# Two differences from CI (classify_changes.py --local): a ci.yml edit alone runs only the workflow checks (this script
# never executes ci.yml), and the pin, native and jvm steps cover only the native modules that changed (native_modules:
# the runtime and every engine when the runtime or anything outside an engine's native/ changed; the host builds and
# JVM tests also take every engine whose sources changed). Native builds go
# through ccache when it is installed (KGGML_CCACHE=0 turns that off).
#
# Usage: ./scripts/ci-local.sh [--only <steps>] [--skip <steps>] [--strict] [--clean] [--full] [--plan]
#   steps (comma-separated): parity,lint,gitleaks,pin,native,jvm,android,sample,snippets,release,check,baseline,coverage,
#                            instrumented,ios-apps,sample-audit,samples-at-tag,sanitizers,bench
#   sample-audit  (only with --only) one-off whisper-only-minimal binary symbol audit (desktop + android APK)
#   samples-at-tag (only with --only) both samples at a release tag built against that release on Maven Central
#                 (scripts/ci/samples-at-tag.sh, on macOS also their iOS frameworks and Xcode apps; tag from
#                 KGGML_SAMPLES_TAG, default v<LATEST_RELEASE>)
#   coverage      (only with --only) merged Kover report of every JVM test + line/branch floors (scripts/ci/coverage.sh),
#                 then (Linux) the llvm-cov report of the native CTest suites (scripts/ci/native-coverage.sh, report-only)
#   instrumented  (only with --only) every Android instrumented suite on a connected device / KGGML_AVD emulator
#                 with the real native libraries (scripts/ci/run-android-instrumented.sh)
#   sanitizers    (only with --only, Linux x86_64 / macOS arm64) ASan+UBSan and TSan builds of the runtime and
#                 engine CTest suites, then 60 s per libFuzzer target (whisper PCM; llama grammar / state / image)
#                 (scripts/ci/native-sanitizers.sh all; build/native*-asan, build/native*-tsan, build/native*-fuzz;
#                 fuzzing needs Clang + libFuzzer)
#   ios-apps      (only with --only, macOS) the samples' Xcode host apps for the simulator and devices, unsigned
#                 (scripts/ios/build-apple-static.sh + scripts/ios/build-sample-apps.sh)
#   bench         (only with --only) the benchmark suite on the host CPU (#288): scripts/ci/benchmark.py fetch-models
#                 (about 1.7 GB, cached in ~/.cache/kggml/bench-models) and run --set ci on the host native builds
#                 (--only native,bench builds them first); prints the table, writes build/benchmarks/report.json
#   --full     run every non-opt-in step and sub-check regardless of what changed (like the ci:full label). Stands in
#              for the Linux CI job when a runner fails or hangs (AGENTS.md "When a runner fails or hangs").
#   --plan     print the classification and which steps would run, then exit without running anything
#   --strict   fail instead of skipping when a tool (gitleaks, clang-tidy, Android NDK/SDK) is missing
#   --clean    pass --clean to the host native build
#   The Android NDK comes from ANDROID_NDK_HOME / ANDROID_NDK_ROOT, else the newest NDK under
#   ANDROID_HOME, ANDROID_SDK_ROOT, local.properties sdk.dir, or /opt/android-sdk.
#   Steps named with --only always run, with every sub-check.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# Make sure commit attribution hooks (.githooks/) are active in this clone.
./scripts/install-git-hooks.sh

# ccache for every native build, as in CI (the Android builds read the launcher variables, the host builds pick ccache
# themselves (scripts/ci/cmake-dev-checks.sh) and follow them, the Xcode-generated Apple
# static builds KGGML_APPLE_CCACHE): repeat runs, and fresh cloud-session checkouts with a warm ~/.cache/ccache,
# recompile only what changed. An explicit launcher setting wins; KGGML_CCACHE=0 turns it off.
if [[ "${KGGML_CCACHE:-1}" != "0" ]] && command -v ccache >/dev/null 2>&1; then
  export CMAKE_C_COMPILER_LAUNCHER="${CMAKE_C_COMPILER_LAUNCHER-ccache}"
  export CMAKE_CXX_COMPILER_LAUNCHER="${CMAKE_CXX_COMPILER_LAUNCHER-ccache}"
  export KGGML_APPLE_CCACHE="${KGGML_APPLE_CCACHE:-1}"
fi

all_steps=(parity lint gitleaks pin native jvm android sample snippets release check baseline coverage instrumented ios-apps
  sample-audit samples-at-tag sanitizers bench)
only=""
skip=""
strict=0
clean_flag=()
full=0
plan=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)
      only="${2:?--only needs a step list}"
      shift
      ;;
    --skip)
      skip="${2:?--skip needs a step list}"
      shift
      ;;
    --strict) strict=1 ;;
    --clean) clean_flag=(--clean) ;;
    --full) full=1 ;;
    --plan) plan=1 ;;
    -h | --help)
      sed -n '2,53p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

in_list() { [[ ",$2," == *",$1,"* ]]; }

# Which checks run: the same scripts/ci/classify_changes.py rules that gate the PR workflows (ci.yml jobs and steps,
# repo-hygiene.yml jobs and script tests), applied to everything that differs from the merge base with origin/main:
# commits, staged and unstaged edits, and untracked files. --full (like the ci:full label) or --only enables
# everything; no origin/main or a classifier error fails safe the same way (--all).
ci_on=" "
native_modules=all
jvm_modules=all
classify() {
  local base specs out
  local -a args=(--all)
  base="$(git merge-base HEAD origin/main 2>/dev/null || true)"
  if [[ ${full} -eq 0 && -z "${only}" ]]; then
    if [[ -n "${base}" ]]; then
      # STATUS<TAB>path[<TAB>binary] specs: working tree vs the merge base, then untracked files.
      specs="$(
        binaries="$(git -c core.quotePath=false diff --numstat --no-renames "${base}" | awk -F'\t' '$1 == "-" && $2 == "-" { print $3 }')"
        git -c core.quotePath=false diff --name-status --no-renames "${base}" | while IFS=$'\t' read -r status path; do
          if grep -qxF -- "${path}" <<<"${binaries}"; then
            printf '%s\t%s\tbinary\n' "${status:0:1}" "${path}"
          else printf '%s\t%s\n' "${status:0:1}" "${path}"; fi
        done
        git -c core.quotePath=false ls-files --others --exclude-standard | sed $'s/^/A\t/'
      )"
      # --local: a ci.yml edit runs no platform step here (nothing below executes ci.yml).
      args=(--paths-stdin --local)
    else
      echo "classify: no merge base with origin/main; running every check (--all)" >&2
    fi
  fi
  if ! out="$(python3 scripts/ci/classify_changes.py "${args[@]}" <<<"${specs:-}")"; then
    echo "classify: scripts/ci/classify_changes.py failed; running every check (--all)" >&2
    out="$(python3 scripts/ci/classify_changes.py --all)"
  fi
  ci_on=" $(sed -n 's/^\([a-z_]*\)=true$/\1/p' <<<"${out}" | tr '\n' ' ')"
  # The native modules the change needs (classify_changes.py output native_modules; "all" or a list).
  native_modules="$(sed -n 's/^native_modules=//p' <<<"${out}")"
  [[ -n "${native_modules}" ]] || native_modules=all
  # The host builds and native-backed JVM tests also cover every engine whose sources changed (a whisper jvmTest edit
  # next to a llama native one still runs :kggml-whisper:jvmTest, as CI does); shared Kotlin or the cross-engine
  # tests need them all.
  jvm_modules="${native_modules}"
  local status path rest
  if [[ "${native_modules}" != all ]]; then
    while IFS=$'\t' read -r status path rest; do
      case "${path}" in
        kggml-core-api/src/* | kggml-runtime/src/* | kggml-test-support/src/* | integration-tests/*)
          jvm_modules=all
          break
          ;;
        kggml-transcribe-fastconformer/src/*)
          # transcribe's add-on (issue #403): its libraries and JVM tests come with transcribe's.
          [[ " ${jvm_modules} " == *" transcribe "* ]] || jvm_modules+=" transcribe"
          ;;
        kggml-whisper/src/* | kggml-llama/src/* | kggml-diffusion/src/* | kggml-upscaler/src/* | kggml-transcribe/src/*)
          path="${path#kggml-}"
          path="${path%%/*}"
          [[ " ${jvm_modules} " == *" ${path} "* ]] || jvm_modules+=" ${path}"
          ;;
      esac
    done <<<"${specs:-}"
  fi
}
on() { [[ "${ci_on}" == *" $1 "* ]]; }
# native_in <module>: the change needs this native module (whisper, llama, diffusion, upscaler, transcribe, vulkan, opencl;
# runtime = all).
native_in() { [[ "${native_modules}" == "all" || " ${native_modules} " == *" $1 "* ]]; }
# jvm_in <engine>: its host build and native-backed JVM tests run (native_modules plus engines with changed sources).
jvm_in() { [[ "${jvm_modules}" == "all" || " ${jvm_modules} " == *" $1 "* ]]; }

# The CI job this host stands in for: the Ubuntu job, and on a macOS host also the macOS job (host build, CTest,
# linkage audits, jvmTest; ci.yml gates those on the same outputs).
job_on() { on ci_linux || { [[ "$(uname -s)" == Darwin ]] && on ci_macos; }; }

selected() {
  local step="$1"
  if [[ -n "${only}" ]]; then
    in_list "${step}" "${only}"
    return
  fi
  in_list "${step}" "${skip}" && return 1
  # Opt-in steps: coverage re-runs every JVM test with the Kover agent; instrumented needs a device; ios-apps builds
  # the Apple static libraries and both Xcode apps; sample-audit runs the one-off whisper-only-minimal binary symbol audit;
  # sanitizers rebuilds every native project twice (ASan+UBSan, TSan) and runs nightly in CI; bench downloads 1.7 GB
  # of models and runs for many minutes (benchmarks.yml, nightly).
  # samples-at-tag builds a published release's samples from Maven Central (post-release.yml, after a release).
  case "${step}" in coverage | instrumented | ios-apps | sample-audit | samples-at-tag | sanitizers | bench) return 1 ;; esac
  case "${step}" in
    parity | gitleaks) return 0 ;;     # repo-hygiene.yml: each sub-check is gated below; secret-scan runs on every PR
    lint | check | snippets) job_on ;; # Ubuntu job: lint, then `./gradlew check` (incl. :docs-snippets)
    pin | native | android) job_on && on ci_native ;;
    jvm) job_on && { on ci_native || { [[ "$(uname -s)" == Darwin ]] && on ci_macos_jvm; }; } ;;
    sample) job_on && on ci_samples_packaging ;;
    release) job_on && on ci_release_dry_run ;;
    # ci.yml Ubuntu job, last step (it replaces the release trees the steps before use; #329).
    baseline) on ci_linux && { on ci_full || on ci_release_dry_run; } ;;
    *) return 0 ;;
  esac
}

# Prints the Android NDK to use, or fails. Explicit NDK variables win (in CI's order of precedence);
# otherwise the newest NDK under an SDK root is used: $ANDROID_HOME, $ANDROID_SDK_ROOT,
# sdk.dir from local.properties, then /opt/android-sdk (where the cloud setup script installs it).
# Only directories that actually contain an NDK toolchain file are accepted.
is_ndk() { [[ -n "$1" && -f "$1/build/cmake/android.toolchain.cmake" ]]; }
find_ndk() {
  local candidate sdk sdk_dir=""
  for candidate in "${ANDROID_NDK_LATEST_HOME:-}" "${ANDROID_NDK_HOME:-}" "${ANDROID_NDK_ROOT:-}"; do
    if is_ndk "${candidate}"; then
      echo "${candidate}"
      return 0
    fi
  done
  if [[ -f local.properties ]]; then
    sdk_dir="$(sed -n 's/^sdk\.dir=//p' local.properties | tail -n 1)"
  fi
  for sdk in "${ANDROID_HOME:-}" "${ANDROID_SDK_ROOT:-}" "${sdk_dir}" "${HOME}/Library/Android/sdk" /opt/android-sdk; do
    [[ -n "${sdk}" && -d "${sdk}/ndk" ]] || continue
    candidate="$(find "${sdk}/ndk" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)"
    if is_ndk "${candidate}"; then
      echo "${candidate}"
      return 0
    fi
  done
  return 1
}

# Prints the Android SDK root for Gradle, or fails.
find_sdk() {
  local sdk sdk_dir=""
  if [[ -f local.properties ]]; then
    sdk_dir="$(sed -n 's/^sdk\.dir=//p' local.properties | tail -n 1)"
  fi
  for sdk in "${ANDROID_HOME:-}" "${ANDROID_SDK_ROOT:-}" "${sdk_dir}" "${HOME}/Library/Android/sdk" /opt/android-sdk; do
    if [[ -n "${sdk}" && -d "${sdk}/platforms" ]]; then
      echo "${sdk}"
      return 0
    fi
  done
  return 1
}

# Like ci.yml: warnings in Kggml's own C/C++ sources are errors in every native build this script starts (issue #204;
# read by kggml-runtime/native/cmake/kggml-common.cmake at every configure). KGGML_WERROR=0 in the caller's environment
# turns it off for a local experiment.
export KGGML_WERROR="${KGGML_WERROR:-1}"

# The Android audits call readelf, which macOS does not ship. Without one on PATH, use the NDK's
# llvm-readelf (GNU-compatible output when invoked as `readelf`).
if ! command -v readelf >/dev/null 2>&1 && ndk="$(find_ndk)"; then
  for tool in "${ndk}"/toolchains/llvm/prebuilt/*/bin/llvm-readelf; do
    [[ -x "${tool}" ]] || continue
    mkdir -p build/ci-tools
    ln -sf "${tool}" build/ci-tools/readelf
    export PATH="${REPO_ROOT}/build/ci-tools:${PATH}"
    break
  done
fi

# This gate mirrors the Ubuntu job, where iOS targets are disabled. On macOS `check` would also publish iOS
# klibs to the BOM verification repo (which fails for modules without sources, e.g. :kggml-llama) and run the
# simulator tests; both belong to the ci.yml macOS job, so leave them out here.
mac_check_args=()
sample_check_args=()
if [[ "$(uname -s)" == Darwin ]]; then
  for target in IosArm64 IosSimulatorArm64; do
    mac_check_args+=(-x "publish${target}PublicationToKggmlVerificationRepository")
  done
  mac_check_args+=(-x iosSimulatorArm64Test)
  sample_check_args=(-x iosSimulatorArm64Test)
fi

results=()
run_started=${SECONDS}
record() { results+=("$(printf '%-9s %s' "$1" "$2")"); }
# duration <seconds>: "42s", "3m05s" or "1h02m03s".
duration() {
  local s="$1"
  if ((s >= 3600)); then
    printf '%dh%02dm%02ds' $((s / 3600)) $((s % 3600 / 60)) $((s % 60))
  elif ((s >= 60)); then
    printf '%dm%02ds' $((s / 60)) $((s % 60))
  else
    printf '%ds' "${s}"
  fi
}
missing() {
  if [[ ${strict} -eq 1 ]]; then
    echo "FAIL: $2" >&2
    record "$1" "FAIL (missing tool)"
    summary
    exit 1
  fi
  echo "SKIP: $2" >&2
  record "$1" "SKIPPED ($2)"
}
summary() {
  echo
  echo "==== ci-local summary ($(git rev-parse --short HEAD), $(uname -s), $(duration $((SECONDS - run_started)))) ===="
  printf '%s\n' "${results[@]}"
}
run_step() {
  local step="$1"
  shift
  echo
  echo "==== [${step}] $* ===="
  local started=${SECONDS} elapsed
  if "$@"; then
    elapsed="$(duration $((SECONDS - started)))"
    record "${step}" "PASS (${elapsed})"
    echo "==== [${step}] PASS in ${elapsed}"
  else
    elapsed="$(duration $((SECONDS - started)))"
    record "${step}" "FAIL (${elapsed})"
    echo "==== [${step}] FAIL after ${elapsed}"
    summary
    exit 1
  fi
}
# run_when <classifier output> <step> <command...>: a check that CI runs only when that output is set.
run_when() {
  local key="$1"
  shift
  if on "${key}"; then run_step "$@"; else record "$1" "skipped (no relevant changes)"; fi
}

classify
ci_list="${ci_on# }"
ci_list="${ci_list% }"
echo "==== classification (scripts/ci/classify_changes.py): ${ci_list:-(none: secret scan only)}"
echo "==== native modules (pin, native, jvm, android): ${native_modules}; host builds + JVM tests: ${jvm_modules}"
if [[ ${plan} -eq 1 ]]; then
  for step in "${all_steps[@]}"; do
    if selected "${step}"; then echo "run   ${step}"; else echo "skip  ${step}"; fi
  done
  exit 0
fi

for step in "${all_steps[@]}"; do
  if ! selected "${step}"; then
    record "${step}" "skipped (not selected / no relevant changes)"
    continue
  fi
  case "${step}" in
    parity)
      # repo-hygiene.yml: one job (or script-tests step) per classifier output.
      run_when agent_parity parity ./scripts/verify-agent-parity.sh
      run_when test_wait_pr_checks waiter ./scripts/tests/test-wait-pr-checks.sh
      run_when workflow_audit runners ./scripts/ci/verify-hosted-runners.sh
      run_when workflow_audit rn-test ./scripts/tests/test-verify-hosted-runners.sh
      # CodeQL on every ready PR, no PR opened with GITHUB_TOKEN (OpenSSF Scorecard SAST, #265).
      run_when workflow_audit sast python3 -I ./scripts/ci/sast_coverage.py audit
      run_when workflow_audit sast-test python3 -I ./scripts/tests/test_sast_coverage.py
      # actionlint + zizmor on the workflows and dependabot.yml with the pinned versions (#204).
      if ! on workflow_audit; then
        record wf-lint "skipped (no relevant changes)"
      elif ./scripts/ci/lint-workflows.sh --find >/dev/null 2>&1; then
        run_step wf-lint ./scripts/ci/lint-workflows.sh
        run_step wl-test ./scripts/tests/test-lint-workflows.sh
      else
        missing wf-lint "pinned actionlint/zizmor/ShellCheck not installed (scripts/ci/setup/linux.sh --workflow-lint)"
      fi
      run_when test_verify_release rel-test ./scripts/tests/test-verify-release.sh
      run_when test_verify_release rv-test ./scripts/tests/test-release-versions.sh
      run_when test_verify_release notes-test ./scripts/tests/test-release-notes.sh
      run_when test_verify_release upload-test python3 -I ./scripts/tests/test_upload_central_bundle.py
      run_when test_check_native_arch arch-test ./scripts/tests/test-check-native-arch.sh
      run_when test_check_c_abi cabi-test ./scripts/tests/test-check-c-abi.sh
      run_when test_audit_pe_linkage pe-test ./scripts/tests/test-audit-pe-linkage.sh
      run_when test_check_jni_critical jc-test ./scripts/tests/test-check-jni-critical.sh
      run_when test_native_werror werror-test ./scripts/tests/test-native-werror.sh
      run_when test_osv_scan osv-test ./scripts/tests/test-osv-scan.sh
      run_when test_aggregate_profiles agg-test ./scripts/tests/test-aggregate-profiles.sh
      run_when test_benchmark bench-test ./scripts/tests/test-benchmark.sh
      run_when test_sbom sbom-test ./scripts/tests/test-sbom.sh
      run_when test_audit_hardening hard-test ./scripts/tests/test-audit-hardening.sh
      run_when test_audit_glibc_baseline glibc-test ./scripts/tests/test-audit-glibc-baseline.sh
      run_when test_cmake_dev_checks cdc-test ./scripts/tests/test-cmake-dev-checks.sh
      run_when test_publish_snapshot snap-test ./scripts/tests/test-publish-snapshot.sh
      run_when test_api_docs apidoc-test ./scripts/tests/test-api-docs.sh
      run_when test_audit_binary_symbols abs-test ./scripts/tests/test-audit-binary-symbols.sh
      run_when test_audit_apple_single_ggml asg-test ./scripts/tests/test-audit-apple-single-ggml.sh
      # repo-hygiene.yml job changelog (every PR): a fragment for published-module changes, `### Upgrading` for removed
      # API dump lines (Changelog: none trailer or KGGML_CHANGELOG_SKIP=1 for the no-changelog label).
      if changelog_base="$(git merge-base HEAD origin/main 2>/dev/null)"; then
        run_step changelog python3 -I scripts/ci/release_notes.py check --base "${changelog_base}"
      else
        run_step changelog python3 -I scripts/ci/release_notes.py check
      fi
      # repo-hygiene.yml job wrapper-validation (every PR; gradle-wrapper-validation.yml, also on pushes to main): the
      # three Gradle wrappers' jar and distribution checksums against Gradle's published ones (CI also runs
      # gradle/actions/wrapper-validation, #263, #355).
      run_step wrappers ./scripts/ci/verify-gradle-wrappers.sh
      run_step wr-test ./scripts/tests/test-verify-gradle-wrappers.sh
      run_when license_audit license ./scripts/ci/verify-licenses.sh
      run_when license_audit l-test ./scripts/tests/test-verify-licenses.sh
      run_when docs_audit docs ./scripts/ci/verify-docs.sh
      run_when docs_audit docs-test ./scripts/tests/test-verify-docs.sh
      # First-party C/C++ formatting with the pinned clang-format (#142).
      if ! on format_audit; then
        record clang-fmt "skipped (no relevant changes)"
      elif ./scripts/ci/check-clang-format.sh --find >/dev/null 2>&1; then
        run_step clang-fmt ./scripts/ci/check-clang-format.sh
        run_step cf-test ./scripts/tests/test-check-clang-format.sh
      else
        missing clang-fmt "clang-format 18 not installed (scripts/ci/setup/linux.sh --clang-format)"
      fi
      # First-party CMake formatting with the pinned gersemi (#204).
      if ! on format_audit; then
        record cmake-fmt "skipped (no relevant changes)"
      elif ./scripts/ci/check-cmake-format.sh --find >/dev/null 2>&1; then
        run_step cmake-fmt ./scripts/ci/check-cmake-format.sh
        run_step cmf-test ./scripts/tests/test-check-cmake-format.sh
      else
        missing cmake-fmt "pinned gersemi not installed (scripts/ci/setup/linux.sh --cmake-format)"
      fi
      # ShellCheck + shfmt on first-party shell scripts with the pinned versions (#204).
      if ! on shell_lint; then
        record shell-lint "skipped (no relevant changes)"
      elif ./scripts/ci/lint-shell.sh --find >/dev/null 2>&1; then
        run_step shell-lint ./scripts/ci/lint-shell.sh
        run_step sl-test ./scripts/tests/test-lint-shell.sh
      else
        missing shell-lint "pinned ShellCheck/shfmt not installed (scripts/ci/setup/linux.sh --shell-lint)"
      fi
      # Ruff (lint + format) + mypy on first-party Python scripts with the pinned versions (#204).
      if ! on python_lint; then
        record py-lint "skipped (no relevant changes)"
      elif ./scripts/ci/lint-python.sh --find >/dev/null 2>&1; then
        run_step py-lint ./scripts/ci/lint-python.sh
        run_step pl-test ./scripts/tests/test-lint-python.sh
      else
        missing py-lint "pinned Ruff/mypy not installed (scripts/ci/setup/linux.sh --python-lint)"
      fi
      run_when test_audit_history h-test ./scripts/tests/test-audit-history.sh
      run_when test_classify_changes cls-test ./scripts/tests/test-classify-changes.sh
      run_when test_gradle_strict gs-test ./scripts/tests/test-gradle-strict.sh
      run_when test_samples_at_tag sat-test ./scripts/tests/test-samples-at-tag.sh
      run_when test_report_nightly_failure nr-test ./scripts/tests/test-report-nightly-failure.sh
      run_when test_report_nightly_failure cq-test ./scripts/tests/test-codeql-kotlin-diagnose.sh
      run_when test_sync_session_checkout ss-test ./scripts/tests/test-sync-session-checkout.sh
      run_when test_native_size_report size-test ./scripts/tests/test-native-size-report.sh
      ;;
    lint)
      # ktlint (Spotless) + Detekt, as in the Ubuntu job (`./gradlew spotlessApply` fixes formatting).
      run_step lint ./scripts/ci/lint.sh
      ;;
    gitleaks)
      if command -v gitleaks >/dev/null 2>&1; then
        run_step gitleaks gitleaks git --redact --no-banner --config .gitleaks.toml
        # Full history of every ref: gitleaks plus blob-size, credential-file, binary, key and local-path audit.
        run_step history ./scripts/ci/audit-history.sh
      else
        missing gitleaks "gitleaks not installed"
      fi
      ;;
    pin)
      # The pins of the changed native modules (every one when the runtime / ggml or .gitmodules changed).
      if [[ "${native_modules}" == "all" ]]; then run_step pin ./scripts/ci/verify-ggml-pin.sh; fi
      # Known OSV advisories for the pinned submodule commits (#204): report-only, needs the network.
      run_step osv ./scripts/ci/osv-scan.sh
      if native_in whisper; then run_step w-pin ./scripts/ci/verify-whisper-pin.sh; fi
      if native_in llama; then run_step l-pin ./scripts/ci/verify-llama-pin.sh; fi
      # :kggml-upscaler builds from the same stable-diffusion.cpp pin (#292).
      if native_in diffusion || native_in upscaler; then run_step d-pin ./scripts/ci/verify-diffusion-pin.sh; fi
      if native_in transcribe; then run_step t-pin ./scripts/ci/verify-transcribe-pin.sh; fi
      ;;
    native)
      # The runtime and the changed engines (native_modules). The engines link the runtime, so it is always built,
      # but tested and audited only when it is in scope; a GPU add-on alone has no host build here, except that the
      # runtime's CTest suite tests the patched OpenCL backend on a stub (kggml-runtime/native/tests/opencl, #564).
      host_engines=()
      for engine in whisper llama diffusion upscaler transcribe; do
        if jvm_in "${engine}"; then host_engines+=("${engine}"); fi
      done
      run_step jni-crit ./scripts/ci/check-jni-critical.sh
      if [[ "${native_modules}" != "all" && ${#host_engines[@]} -eq 0 ]] && ! native_in opencl; then
        echo "native: no host native module changed (native_modules: ${native_modules}); host builds skipped"
        continue
      fi
      tidy_modules=()
      if [[ "${native_modules}" == "all" ]]; then
        run_step native ./kggml-runtime/native/scripts/build-host.sh ${clean_flag[@]+"${clean_flag[@]}"}
        run_step audit ./scripts/ci/audit-host-linkage.sh
        run_step cpu-static ./scripts/ci/test-cpu-static-variants.sh
        tidy_modules+=(kggml-runtime)
      elif native_in opencl; then
        run_step native ./kggml-runtime/native/scripts/build-host.sh ${clean_flag[@]+"${clean_flag[@]}"}
        tidy_modules+=(kggml-runtime)
      else
        run_step native ./kggml-runtime/native/scripts/build-host.sh --skip-ctest ${clean_flag[@]+"${clean_flag[@]}"}
      fi
      abi_modules="kggml-runtime"
      for engine in "${host_engines[@]}"; do
        run_step "${engine}" "./kggml-${engine}/native/scripts/build-host.sh" ${clean_flag[@]+"${clean_flag[@]}"}
        run_step "${engine:0:1}-audit" "./scripts/ci/audit-${engine}-linkage.sh" host
        abi_modules+=" kggml-${engine}"
        tidy_modules+=("kggml-${engine}")
      done
      run_step c-abi ./scripts/ci/check-c-abi.sh --modules "${abi_modules}"
      if [[ -n "${CLANG_TIDY:-}" ]] || compgen -c clang-tidy | grep -qE '^clang-tidy(-[0-9]+)?$'; then
        run_step tidy ./scripts/ci/clang-tidy.sh "${tidy_modules[@]}"
      else
        missing tidy "clang-tidy not installed (scripts/ci/setup/linux.sh --clang-tidy)"
      fi
      ;;
    jvm)
      # Every native-backed JVM test, or only the changed engines' (the runtime's and the cross-engine
      # :integration-tests need every host library, which a scoped native step does not build).
      if [[ "${jvm_modules}" == "all" ]]; then
        jvm_tasks=(:kggml-runtime:jvmTest :kggml-whisper:jvmTest :kggml-llama:jvmTest :kggml-llama-multimodal:jvmTest :kggml-llama-agent:jvmTest :kggml-diffusion:jvmTest :kggml-diffusion-tokenizer-t5:jvmTest :kggml-diffusion-tokenizer-umt5:jvmTest
          :kggml-diffusion-tokenizer-qwen:jvmTest :kggml-diffusion-tokenizer-mistral:jvmTest :kggml-upscaler:jvmTest
          :kggml-transcribe:jvmTest :kggml-transcribe-fastconformer:jvmTest :integration-tests:jvmTest)
      else
        jvm_tasks=()
        for engine in whisper llama diffusion upscaler transcribe; do
          if jvm_in "${engine}"; then jvm_tasks+=(":kggml-${engine}:jvmTest"); fi
        done
        # llama's add-ons (issues #450, #407) are built by llama's native project.
        if jvm_in llama; then jvm_tasks+=(":kggml-llama-multimodal:jvmTest" ":kggml-llama-agent:jvmTest"); fi
        # transcribe's FastConformer add-on (issue #403) is built by transcribe's native project.
        if jvm_in transcribe; then jvm_tasks+=(":kggml-transcribe-fastconformer:jvmTest"); fi
        if jvm_in diffusion; then
          for vocab in t5 umt5 qwen mistral; do jvm_tasks+=(":kggml-diffusion-tokenizer-${vocab}:jvmTest"); done
        fi
      fi
      if [[ ${#jvm_tasks[@]} -gt 0 ]]; then
        run_step jvm ./scripts/ci/gradle-strict.sh "${jvm_tasks[@]}" -Pkggml.requireNative=true -Pkggml.werror=true --console=plain
      else
        echo "jvm: no host native module changed (native_modules: ${native_modules}); native JVM tests skipped"
      fi
      ;;
    android)
      # Android Lint on the library modules and both samples (#204): needs only the SDK.
      if sdk="$(find_sdk)"; then
        export ANDROID_HOME="${sdk}"
        run_step a-lint ./scripts/ci/android-lint.sh
      else
        missing a-lint "Android SDK not found (set ANDROID_HOME)"
      fi
      if ndk="$(find_ndk)"; then
        echo "Using Android NDK: ${ndk}"
        export ANDROID_NDK_HOME="${ndk}"
        # The runtime plus the changed engines / GPU add-ons, with their linkage audits (as ci.yml's Ubuntu job).
        run_step android ./scripts/ci/build-android-natives.sh "${native_modules:-all}"
      else
        missing android "Android NDK not found (set ANDROID_NDK_HOME or ANDROID_HOME)"
      fi
      ;;
    sample)
      if sdk="$(find_sdk)"; then
        export ANDROID_HOME="${sdk}"
        # Against this checkout (an included build), as in CI: explicit, a release commit defaults to Maven Central.
        run_step sc-check bash -c "cd samples/kggml-showcase && ../../scripts/ci/gradle-strict.sh check -Pkggml.sdk=checkout --console=plain ${sample_check_args[*]:-}"
        run_step s-check bash -c "cd samples/whisper-only-minimal && ../../scripts/ci/gradle-strict.sh check -Pkggml.sdk=checkout --console=plain ${sample_check_args[*]:-}"
        # Where Kggml comes from (kggml.sdk) in the samples' settings: checkout, central, a bad value, outside a checkout.
        run_step s-sdk-test ./scripts/tests/test-sample-sdk.sh
      else
        missing s-check "Android SDK not found (sample checks need ANDROID_HOME)"
      fi
      ;;
    sample-audit)
      run_step sd-audit ./scripts/ci/audit-minimal-sample.sh desktop
      if sdk="$(find_sdk)"; then
        export ANDROID_HOME="${sdk}"
        if ndk="$(find_ndk)"; then
          export ANDROID_NDK_HOME="${ndk}"
          run_step s-audit ./scripts/ci/audit-minimal-sample.sh android
        elif command -v readelf >/dev/null 2>&1; then
          run_step s-audit ./scripts/ci/audit-minimal-sample.sh android
        else
          missing s-audit "Android NDK / readelf not found (APK binary symbol audit)"
        fi
      else
        run_step s-audit-t ./scripts/tests/test-audit-binary-symbols.sh
        missing s-audit "Android SDK not found (APK binary symbol audit)"
      fi
      ;;
    snippets)
      run_step snippets ./scripts/ci/gradle-strict.sh :docs-snippets:compileKotlinJvm -Pkggml.werror=true --console=plain
      ;;
    release)
      # On Linux the iOS components cannot be built; the ci.yml macOS job stages them.
      release_skip=(--skip-targets "ios,macos")
      [[ "$(uname -s)" == Darwin ]] && release_skip=()
      run_step release ./scripts/ci/stage-release.sh --dry-run ${release_skip[@]+"${release_skip[@]}"} -- -Pkggml.werror=true
      ;;
    check)
      if sdk="$(find_sdk)"; then
        export ANDROID_HOME="${sdk}"
        run_step g-check ./scripts/ci/gradle-strict.sh check -Pkggml.werror=true --console=plain ${mac_check_args[@]+"${mac_check_args[@]}"}
        # A failed test run must never come back from the build cache as a pass (issue #571).
        run_step g-failed-tests ./scripts/tests/test-failed-tests-not-cached.sh
        # Publish first, in its own invocation: the configuration cache resolves the consumer graph while configuring.
        run_step g-bom-consumer bash -c "./scripts/ci/gradle-strict.sh publishAllPublicationsToKggmlVerificationRepository ${mac_check_args[*]:-} --console=plain && ./scripts/ci/gradle-strict.sh :kggml-bom:verifyBomConsumerResolution --console=plain"
        # The samples against this checkout, as the Ubuntu job does: packaged (APKs, the minimal one with its native
        # libraries; desktop jar) on sample / native / release changes, only compiled (compileAllTargets) on a library
        # main-source change.
        if on ci_samples_packaging; then
          run_step g-assemble-showcase bash -c "cd samples/kggml-showcase && ../../scripts/ci/gradle-strict.sh -Pkggml.sdk=checkout --console=plain check ${sample_check_args[*]:-} :androidApp:assembleDebug desktopJar"
          run_step g-assemble-minimal bash -c "cd samples/whisper-only-minimal && ../../scripts/ci/gradle-strict.sh -Pkggml.sdk=checkout -Pkggml.bundleNative=true --console=plain check ${sample_check_args[*]:-} :androidApp:assembleDebug"
        elif on ci_samples_compile; then
          run_step g-compile-showcase bash -c "cd samples/kggml-showcase && ../../scripts/ci/gradle-strict.sh compileAllTargets -Pkggml.sdk=checkout --console=plain"
          run_step g-compile-minimal bash -c "cd samples/whisper-only-minimal && ../../scripts/ci/gradle-strict.sh compileAllTargets -Pkggml.sdk=checkout --console=plain"
        else
          record g-samples "skipped (no sample or library main-source changes)"
        fi
      else
        missing check "Android SDK not found (./gradlew check needs ANDROID_HOME)"
      fi
      ;;
    coverage)
      # Same floors as CI (scripts/ci/coverage-floor.env), which are measured with the native-backed tests.
      run_step coverage ./scripts/ci/coverage.sh -Pkggml.requireNative=true -Pkggml.werror=true
      # llvm-cov report of the native CTest suites (report-only; CI: the nightly `sanitizers` job).
      if [[ "$(uname -s)" == Linux ]] && command -v clang++ >/dev/null 2>&1 && command -v llvm-cov >/dev/null 2>&1; then
        run_step n-cov ./scripts/ci/native-coverage.sh ${clean_flag[@]+"${clean_flag[@]}"}
      else
        missing n-cov "native coverage needs a Linux host with clang++ and llvm-cov (scripts/ci/setup/linux.sh --fuzz)"
      fi
      ;;
    baseline)
      # The Linux desktop natives as desktop-natives.yml builds them: in the glibc-baseline container, then audited
      # against glibc 2.35 / GCC 12's libstdc++ (scripts/ci/build-linux-baseline.sh, #329).
      if [[ "$(uname -s)/$(uname -m)" != Linux/x86_64 ]]; then
        missing baseline "the glibc-baseline container build needs a Linux x86_64 host"
      elif ! docker info >/dev/null 2>&1; then
        missing baseline "Docker not found or its daemon is not running (scripts/ci/build-linux-baseline.sh)"
      else
        run_step baseline-x64 ./scripts/ci/build-linux-baseline.sh linux-x86_64 --vulkan --engines
        run_step baseline-arm64 ./scripts/ci/build-linux-baseline.sh linux-aarch64
      fi
      ;;
    sanitizers)
      case "$(uname -s)/$(uname -m)" in
        Linux/x86_64 | Darwin/arm64) run_step sanitizers ./scripts/ci/native-sanitizers.sh all ${clean_flag[@]+"${clean_flag[@]}"} ;;
        *) missing sanitizers "sanitizer builds need a Linux x86_64 or macOS arm64 host" ;;
      esac
      ;;
    samples-at-tag)
      if sdk="$(find_sdk)"; then
        export ANDROID_HOME="${sdk}"
        tag="${KGGML_SAMPLES_TAG:-v$(sed -n 's/^LATEST_RELEASE=//p' gradle.properties | tail -n 1)}"
        run_step samples-at-tag ./scripts/ci/samples-at-tag.sh "${tag}"
      else
        missing samples-at-tag "Android SDK not found (the sample builds need ANDROID_HOME)"
      fi
      ;;
    bench)
      run_step bench-fetch python3 -I scripts/ci/benchmark.py fetch-models --set ci
      run_step bench python3 -I scripts/ci/benchmark.py run --set ci
      ;;
    instrumented)
      if sdk="$(find_sdk)"; then
        export ANDROID_HOME="${sdk}"
        if ndk="$(find_ndk)"; then export ANDROID_NDK_HOME="${ndk}"; fi
        run_step instrumented ./scripts/ci/run-android-instrumented.sh
      else
        missing instrumented "Android SDK not found (instrumented tests need ANDROID_HOME and a device)"
      fi
      ;;
    ios-apps)
      if [[ "$(uname -s)" == Darwin ]] && command -v xcodebuild >/dev/null 2>&1; then
        # The Apple static libraries the checkout's klibs embed (#285; each one skipped when already built).
        run_step apple-libs ./scripts/ios/build-apple-static.sh all
        run_step ios-apps ./scripts/ios/build-sample-apps.sh all
      else
        missing ios-apps "Xcode not found (the iOS apps build on macOS only)"
      fi
      ;;
  esac
done

summary
