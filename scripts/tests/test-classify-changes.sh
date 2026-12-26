#!/usr/bin/env bash
# Tests for scripts/ci/classify_changes.py:
#   1. Verifies every single tracked file in this repository is explicitly classified (zero unclassified-failsafe
#      hits) and matches .github/workflows/ci.yml's on.pull_request.paths filter with 100% parity.
#   2. Exercises every classification category, file extension regex, platform routing (linux / macos / windows),
#      repo-hygiene audit routing, script-test routing, deletion/rename handling, binary detection, unknown-file
#      fail-safe, --all mode, --github-output, --summary, real git diff --base/--head, and --verify-repo failures.
#
# Usage: scripts/tests/test-classify-changes.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CLASSIFIER="${REPO_ROOT}/scripts/ci/classify_changes.py"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

python3 - "${REPO_ROOT}" "${CLASSIFIER}" "${WORK}" <<'PY'
import json
import os
import subprocess
import sys
from pathlib import Path

repo_root = Path(sys.argv[1])
classifier = Path(sys.argv[2])
work = Path(sys.argv[3])

passed = 0
failed = 0


def ok(name: str) -> None:
    global passed
    print(f"  ok   {name}")
    passed += 1


def ko(name: str, detail: str = "") -> None:
    global failed
    msg = f"  FAIL {name}" + (f": {detail}" if detail else "")
    print(msg, file=sys.stderr)
    failed += 1


def run_classify(*args: str, stdin: str | None = None) -> dict:
    proc = subprocess.run(
        [sys.executable, str(classifier), *args, "--json"],
        input=stdin,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def expect_exact(name: str, path_specs: list[str], expected_true: set[str]) -> None:
    report = run_classify("--paths", *path_specs)
    actual_true = {k for k, v in report["outputs"].items() if v}
    expected = set(expected_true)
    if expected & {"ci_linux", "ci_macos", "ci_windows"}:
        expected.add("ci_any")
    if any(k.startswith("test_") for k in expected):
        expected.add("script_tests")
    if actual_true == expected:
        ok(name)
    else:
        ko(name, f"expected={sorted(expected)} actual={sorted(actual_true)}")


# ------------------------------------------------------------------------------
# 0. CI tiers (docs/CI_WORKFLOWS.md, "CI tiers"): ci_full only with --all
# ------------------------------------------------------------------------------
full_report = run_classify("--all")
if full_report["outputs"]["ci_full"] and all(full_report["outputs"].values()):
    ok("--all sets ci_full (and every other output)")
else:
    ko("--all sets ci_full (and every other output)", str(full_report["outputs"]))
tier_report = run_classify("--paths", ".github/workflows/ci.yml", "unknown/file.xyz", "samples/kggml-showcase/x.kt")
if not tier_report["outputs"]["ci_full"]:
    ok("no pull request diff sets ci_full, not even ci.yml or an unclassified file")
else:
    ko("no pull request diff sets ci_full, not even ci.yml or an unclassified file")


# ------------------------------------------------------------------------------
# 1. Whole-repo audit (--verify-repo on this repository)
# ------------------------------------------------------------------------------
verify = subprocess.run(
    [sys.executable, str(classifier), "--verify-repo", "--repo", str(repo_root)],
    capture_output=True,
    text=True,
)
if verify.returncode == 0:
    ok(f"this repository --verify-repo ({verify.stdout.strip()})")
else:
    ko("this repository --verify-repo", verify.stderr.strip())

# ------------------------------------------------------------------------------
# 2. Pure docs, workflow docs, agent mirrors, repo metadata, non-CI workflows
# ------------------------------------------------------------------------------
expect_exact(
    "workflow docs only (docs/RELEASING.md)",
    ["docs/RELEASING.md"],
    {"docs_audit"},
)
expect_exact(
    "public README.md only",
    ["README.md"],
    {"docs_audit"},
)
expect_exact(
    "module native README.md only",
    ["kggml-runtime/native/README.md"],
    {"docs_audit"},
)
expect_exact(
    "agent instructions + mirrors + helper script (PR #110 scenario)",
    [
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        ".gemini/GEMINI.md",
        ".agents/agents/orchestrator.md",
        ".agents/skills/work-on-issue/SKILL.md",
        ".codex/agents/orchestrator.toml",
        "CONTRIBUTING.md",
        ".github/ISSUE_TEMPLATE/engineering-task.md",
        "A\tscripts/issue-status.sh",
    ],
    {"agent_parity", "docs_audit", "shell_lint"},
)
expect_exact(
    "single .gemini/GEMINI.md mirror triggers agent_parity + docs_audit",
    [".gemini/GEMINI.md"],
    {"agent_parity", "docs_audit"},
)
expect_exact(
    "single .codex/agents/*.toml triggers agent_parity only",
    [".codex/agents/orchestrator.toml"],
    {"agent_parity"},
)
expect_exact(
    "single .agents/skills/ SKILL.md triggers agent_parity + docs_audit",
    [".agents/skills/work-on-issue/SKILL.md"],
    {"agent_parity", "docs_audit"},
)
expect_exact(
    "dependabot.yml only (PR #108 scenario) -> workflow_audit only (zizmor audits it; no ci.yml)",
    ["A\t.github/dependabot.yml"],
    {"workflow_audit"},
)
expect_exact(
    "repo metadata (.coderabbit.yaml, .gitignore, .gitleaks.toml, .github/labeler.yml, .githooks)",
    [
        ".coderabbit.yaml",
        ".gitignore",
        ".git-blame-ignore-revs",
        ".gitleaks.toml",
        ".github/labeler.yml",
        ".github/ISSUE_TEMPLATE/config.yml",
        ".githooks/commit-msg",
    ],
    {"shell_lint"},
)
expect_exact(
    "non-ci workflow edit (stale.yml, label.yml, release.yml) -> workflow audit + the CI waiter's trigger tests",
    [".github/workflows/stale.yml", ".github/workflows/label.yml", ".github/workflows/release.yml"],
    {"workflow_audit", "script_tests", "test_wait_pr_checks"},
)
expect_exact(
    "repo-hygiene.yml edit runs all hygiene audits & script tests, not ci.yml",
    [".github/workflows/repo-hygiene.yml"],
    {
        "agent_parity",
        "docs_audit",
        "format_audit",
        "license_audit",
        "python_lint",
        "shell_lint",
        "test_aggregate_profiles",
        "test_api_docs",
        "test_audit_apple_single_ggml",
        "test_audit_binary_symbols",
        "test_audit_glibc_baseline",
        "test_audit_hardening",
        "test_audit_history",
        "test_audit_pe_linkage",
        "test_benchmark",
        "test_check_c_abi",
        "test_check_jni_critical",
        "test_check_native_arch",
        "test_classify_changes",
        "test_cmake_dev_checks",
        "test_gradle_strict",
        "test_native_size_report",
        "test_native_werror",
        "test_osv_scan",
        "test_publish_snapshot",
        "test_report_nightly_failure",
        "test_samples_at_tag",
        "test_sbom",
        "test_sync_session_checkout",
        "test_verify_release",
        "test_wait_pr_checks",
        "workflow_audit",
    },
)
expect_exact(
    "LICENSE only",
    ["LICENSE"],
    {"license_audit"},
)
expect_exact(
    "NOTICE only",
    ["NOTICE"],
    {"license_audit", "docs_audit"},
)
expect_exact(
    "local dev scripts only (ci-local.sh, install-git-hooks.sh, run-android-instrumented.sh)",
    [
        "scripts/ci-local.sh",
        "scripts/install-git-hooks.sh",
        "scripts/ci/run-android-instrumented.sh",
    ],
    {"shell_lint"},
)
expect_exact(
    "snapshot.yml / post-release.yml -> workflow audit + CI waiter + snapshot script test",
    [".github/workflows/snapshot.yml", ".github/workflows/post-release.yml"],
    {"workflow_audit", "script_tests", "test_wait_pr_checks", "test_publish_snapshot"},
)
expect_exact(
    "snapshot script -> its script test only",
    ["scripts/ci/publish-snapshot.sh", "scripts/tests/test-publish-snapshot.sh"],
    {"test_publish_snapshot", "shell_lint"},
)
expect_exact(
    "versioned API reference scripts -> their script test only",
    ["scripts/ci/api-docs.sh", "scripts/ci/dokka-versioning.init.gradle", "scripts/tests/test-api-docs.sh"],
    {"test_api_docs", "shell_lint"},
)
expect_exact(
    "api-docs.yml -> workflow audit + CI waiter + API reference script test",
    [".github/workflows/api-docs.yml"],
    {"workflow_audit", "script_tests", "test_wait_pr_checks", "test_api_docs"},
)
expect_exact(
    "Gradle Maven Central mirror (scripts/gradle/*.init.gradle.kts, install-gradle-mirror.sh) -> all 3 platforms",
    ["scripts/gradle/maven-central-mirror.init.gradle.kts", "scripts/install-gradle-mirror.sh"],
    {"ci_linux", "ci_macos", "ci_windows", "ci_any", "shell_lint"},
)
expect_exact(
    "Kotlin lint config (.editorconfig, Detekt config/baselines, lint.sh) runs the Linux job only",
    [".editorconfig", "config/detekt/detekt.yml", "kggml-llama/detekt-baseline.xml", "scripts/ci/lint.sh"],
    {"ci_linux", "shell_lint"},
)
expect_exact(
    "Kover coverage script and its floor file run the Linux job (coverage step) only",
    ["scripts/ci/coverage.sh", "scripts/ci/coverage-floor.env"],
    {"ci_linux", "shell_lint"},
)
expect_exact(
    "sanitizer scripts run the Linux job only (the sanitizers job itself is nightly / ci:full)",
    ["scripts/ci/native-sanitizers.sh", "scripts/ci/sanitizers/env.sh", "scripts/ci/sanitizers/tsan.supp"],
    {"ci_linux", "shell_lint"},
)
expect_exact(
    "verify_docs.py -> docs audit + the release version helper's tests (release_versions.py imports it)",
    ["scripts/ci/verify_docs.py"],
    {"docs_audit", "script_tests", "test_verify_release", "python_lint"},
)
expect_exact(
    "release_versions.py and its test run no CI job, only the release script tests",
    ["scripts/ci/release_versions.py", "scripts/tests/test-release-versions.sh"],
    {"script_tests", "test_verify_release", "shell_lint", "python_lint"},
)
expect_exact(
    "verify-licenses.sh triggers only license_audit",
    ["scripts/ci/verify-licenses.sh"],
    {"license_audit", "shell_lint"},
)
expect_exact(
    "verify-hosted-runners.sh triggers only workflow_audit",
    ["scripts/ci/verify-hosted-runners.sh"],
    {"workflow_audit", "shell_lint"},
)
expect_exact(
    "wait-pr-checks.sh triggers only test_wait_pr_checks",
    ["scripts/ci/wait-pr-checks.sh"],
    {"test_wait_pr_checks", "shell_lint"},
)
expect_exact(
    "auto-approve-pr.sh and its test trigger only test_wait_pr_checks",
    ["scripts/ci/auto-approve-pr.sh", "scripts/tests/test-auto-approve-pr.sh"],
    {"test_wait_pr_checks", "shell_lint"},
)
expect_exact(
    "pr_workflows.py and its unit test trigger only test_wait_pr_checks + workflow_audit (+ python_lint), not ci.yml",
    ["scripts/ci/pr_workflows.py", "scripts/tests/test_pr_workflows.py"],
    {"test_wait_pr_checks", "workflow_audit", "python_lint"},
)
expect_exact(
    "sast_coverage.py and its unit test trigger only workflow_audit (+ python_lint), not ci.yml",
    ["scripts/ci/sast_coverage.py", "scripts/tests/test_sast_coverage.py"],
    {"workflow_audit", "python_lint"},
)
expect_exact(
    "audit-history.sh triggers only test_audit_history",
    ["scripts/ci/audit-history.sh"],
    {"test_audit_history", "shell_lint"},
)
expect_exact(
    "check-c-abi.sh test triggers only test_check_c_abi",
    ["scripts/tests/test-check-c-abi.sh"],
    {"test_check_c_abi", "shell_lint"},
)
expect_exact(
    "check-c-abi.sh -> Linux native step (C ABI snapshot check) + its script test",
    ["scripts/ci/check-c-abi.sh"],
    {"ci_linux", "ci_native", "shell_lint", "test_check_c_abi"},
)
expect_exact(
    "check-kotlin-abi.sh -> macOS job only (full klib ABI check)",
    ["scripts/ci/check-kotlin-abi.sh"],
    {"ci_macos", "shell_lint"},
)
expect_exact(
    "committed Kotlin ABI dumps -> Linux (check) + macOS (klib check), no native rebuild",
    ["kggml-core-api/api/kggml-core-api.klib.api", "kggml-whisper/api/jvm/kggml-whisper.api"],
    {"ci_linux", "ci_macos"},
)
expect_exact(
    "SessionStart checkout sync script or its test triggers only test_sync_session_checkout",
    ["scripts/sync-session-checkout.sh", "scripts/tests/test-sync-session-checkout.sh"],
    {"test_sync_session_checkout", "shell_lint"},
)
expect_exact(
    "test-gradle-strict.sh triggers only test_gradle_strict",
    ["scripts/tests/test-gradle-strict.sh"],
    {"test_gradle_strict", "shell_lint"},
)
expect_exact(
    "gradle-strict.sh -> every OS + macos_jvm + release dry-run + test_gradle_strict",
    ["scripts/ci/gradle-strict.sh"],
    {
        "ci_linux",
        "ci_macos",
        "ci_macos_jvm",
        "ci_windows",
        "shell_lint",
        "test_gradle_strict",
    },
)
expect_exact(
    "deprecation allowlist -> same as gradle-strict.sh",
    ["scripts/ci/gradle-deprecations-allowlist.txt"],
    {
        "ci_linux",
        "ci_macos",
        "ci_macos_jvm",
        "ci_windows",
        "test_gradle_strict",
    },
)

# ------------------------------------------------------------------------------
# 3. Platform-specific routing & step flags in ci.yml
# ------------------------------------------------------------------------------
expect_exact(
    "Apple/iOS Swift + Xcode app -> macOS + samples_packaging (no native rebuild)",
    [
        "samples/kggml-showcase/iosApp/iosApp/AppDelegate.swift",
        "samples/kggml-showcase/iosApp/iosApp.xcodeproj/project.pbxproj",
    ],
    {"ci_apple_device", "ci_macos", "ci_samples_packaging"},
)
expect_exact(
    "iOS library main Kotlin -> macOS + docs_audit (no native rebuild, no samples packaging)",
    ["kggml-whisper/src/iosMain/kotlin/com/donfuldauer/kggml/whisper/WhisperAppLifecycle.ios.kt"],
    {"ci_macos", "docs_audit"},
)
expect_exact(
    "Apple shared main Kotlin (appleMain) -> macOS + docs_audit",
    ["kggml-whisper/src/appleMain/kotlin/com/donfuldauer/kggml/whisper/AppleWhisperBridge.kt"],
    {"ci_macos", "docs_audit"},
)
for apple_test in (
    "kggml-runtime/src/macosArm64Test/kotlin/com/donfuldauer/kggml/runtime/ExampleTest.kt",
    "kggml-whisper/src/iosSimulatorArm64Test/kotlin/com/donfuldauer/kggml/whisper/IosSimulatorWhisperBackendTest.kt",
    "kggml-whisper/src/appleTest/kotlin/com/donfuldauer/kggml/whisper/AppleNativeWhisperTest.kt",
):
    expect_exact(f"Apple test source set -> macOS only (#93): {apple_test}", [apple_test], {"ci_macos"})
expect_exact(
    "commonTest Kotlin -> Linux + macOS (unchanged by the Apple source-set pattern)",
    ["kggml-whisper/src/commonTest/kotlin/com/donfuldauer/kggml/whisper/WhisperEngineTest.kt"],
    {"ci_linux", "ci_macos"},
)
expect_exact(
    "iOS cinterop .def only -> macOS only (uses the cached Apple static libraries)",
    ["kggml-runtime/src/nativeInterop/cinterop/kggmlRuntime.def"],
    {"ci_macos"},
)
expect_exact(
    "Apple static-library build script + macos setup -> macOS + native + macos_jvm",
    [
        "kggml-runtime/native/scripts/build-apple-static.sh",
        "scripts/ci/setup/macos.sh",
    ],
    {"ci_macos", "ci_macos_jvm", "ci_native", "format_audit", "shell_lint"},
)
expect_exact(
    "scripts/ios/build-sample-apps.sh -> macOS + samples_packaging (no native rebuild)",
    ["scripts/ios/build-sample-apps.sh"],
    {"ci_apple_device", "ci_macos", "ci_samples_packaging", "shell_lint"},
)
expect_exact(
    "Windows setup + arm64 cmd -> Windows + native",
    [
        "scripts/ci/setup/windows.ps1",
        "kggml-runtime/native/scripts/build-windows-arm64.cmd",
    ],
    {"ci_native", "ci_windows"},
)
expect_exact(
    "gradlew.bat only -> Windows only (no native rebuild)",
    ["gradlew.bat"],
    {"ci_windows"},
)
expect_exact(
    "Windows arm64 toolchain cmake -> Windows + native + license_audit",
    ["kggml-runtime/native/cmake/toolchains/arm64-windows-llvm.cmake"],
    {"ci_native", "ci_windows", "format_audit", "license_audit"},
)
expect_exact(
    "Android sample + manifest + ProGuard -> Linux + samples_packaging (no native rebuild)",
    [
        "samples/kggml-showcase/src/androidMain/AndroidManifest.xml",
        "samples/kggml-showcase/src/androidUnitTest/resources/robolectric.properties",
        "kggml-whisper/consumer-rules.pro",
    ],
    {"ci_apple_device", "ci_linux", "ci_samples_packaging"},
)
expect_exact(
    "Android/Linux native build & audit scripts -> Linux + native",
    [
        "kggml-whisper/native/scripts/build-android.sh",
        "scripts/ci/setup/linux.sh",
        "scripts/ci/audit-android-linkage.sh",
        "kggml-llama/native/jni/kggml_llama_jni.map",
    ],
    {"ci_linux", "ci_native", "format_audit", "shell_lint", "workflow_audit"},
)
expect_exact(
    "GPU add-on audit + desktop Vulkan staging scripts (#92) -> Linux + Windows + native",
    ["scripts/ci/audit-gpu-addon.sh", "kggml-runtime-vulkan/native/scripts/build-host.sh"],
    {"ci_linux", "ci_native", "ci_vulkan_desktop", "ci_windows", "shell_lint"},
)
expect_exact(
    "Windows desktop Vulkan add-on build script (#92) -> Windows + native",
    ["kggml-runtime-vulkan/native/scripts/build-windows-x64.cmd"],
    {"ci_native", "ci_vulkan_desktop", "ci_windows"},
)
expect_exact(
    "Android library androidMain Kotlin -> Linux + docs_audit + samples_compile (no native rebuild)",
    ["kggml-runtime/src/androidMain/kotlin/com/donfuldauer/kggml/runtime/AndroidRuntimeLoader.kt"],
    {"ci_linux", "docs_audit", "ci_samples_compile"},
)
expect_exact(
    "OpenCL native submodule -> Linux + native + license_audit",
    ["kggml-runtime-opencl/native/third_party/OpenCL-Headers"],
    {"ci_linux", "ci_native", "license_audit"},
)
expect_exact(
    "Vulkan native CMake + submodule (Android + desktop Linux / Windows, #92) -> Linux + Windows + native + license_audit",
    [
        "kggml-runtime-vulkan/native/CMakeLists.txt",
        "kggml-runtime-vulkan/native/third_party/Vulkan-Headers",
    ],
    {"ci_linux", "ci_native", "ci_vulkan_desktop", "ci_windows", "format_audit", "license_audit"},
)
expect_exact(
    "docs-snippets Kotlin source -> Linux + docs_audit (no native rebuild)",
    ["docs-snippets/src/commonMain/kotlin/com/donfuldauer/kggml/docs/WhisperSnippets.kt"],
    {"ci_linux", "docs_audit"},
)
expect_exact(
    "host build + linkage audit -> Linux + macOS + native + macos_jvm",
    [
        "kggml-runtime/native/scripts/build-host.sh",
        "scripts/ci/audit-host-linkage.sh",
        "scripts/ci/test-cpu-static-variants.sh",
    ],
    {"ci_linux", "ci_macos", "ci_macos_jvm", "ci_native", "shell_lint"},
)
expect_exact(
    "stage-release.sh only -> Linux + macOS + release_dry_run (no native rebuild, no macos_jvm)",
    ["scripts/ci/stage-release.sh"],
    {"ci_apple_device", "ci_linux", "ci_macos", "ci_release_dry_run", "shell_lint"},
)
expect_exact(
    "verify-api-docs.sh -> Linux + macOS + release_dry_run (no native rebuild, no macos_jvm)",
    ["scripts/ci/verify-api-docs.sh"],
    {"ci_apple_device", "ci_linux", "ci_macos", "ci_release_dry_run", "shell_lint"},
)
expect_exact(
    "Dokka overview pages (Module.md, docs/api/) -> Linux + release_dry_run + docs_audit",
    ["kggml-whisper/Module.md", "docs/api/Kggml.md"],
    {"ci_apple_device", "ci_linux", "ci_release_dry_run", "docs_audit"},
)
expect_exact(
    "verify_release.py -> Linux + macOS + release_dry_run + test_verify_release",
    ["scripts/ci/verify_release.py"],
    {"ci_apple_device", "ci_linux", "ci_macos", "ci_release_dry_run", "python_lint", "test_verify_release"},
)
expect_exact(
    "check_native_arch.py -> Linux + Windows + native + test_check_native_arch",
    ["scripts/ci/check_native_arch.py"],
    {"ci_linux", "ci_native", "ci_windows", "python_lint", "test_check_native_arch"},
)
expect_exact(
    "audit_pe_linkage.py -> Linux + Windows + native + test_audit_pe_linkage",
    ["scripts/ci/audit_pe_linkage.py"],
    {"ci_linux", "ci_native", "ci_windows", "python_lint", "test_audit_pe_linkage"},
)
expect_exact(
    "test-audit-pe-linkage.sh -> test_audit_pe_linkage only",
    ["scripts/tests/test-audit-pe-linkage.sh"],
    {"test_audit_pe_linkage", "shell_lint"},
)
expect_exact(
    "engine build-windows-arm64.cmd -> Windows + native",
    ["kggml-llama/native/scripts/build-windows-arm64.cmd"],
    {"ci_native", "ci_windows"},
)
expect_exact(
    "python.sh -> Linux + Windows + agent_parity + the Python-script tests",
    ["scripts/ci/python.sh"],
    {
        "ci_linux",
        "ci_windows",
        "agent_parity",
        "test_verify_release",
        "test_check_native_arch",
        "test_audit_pe_linkage",
        "test_native_size_report",
        "test_osv_scan",
        "test_sbom",
        "shell_lint",
    },
)
expect_exact(
    "test-cmake-dev-checks.sh -> test_cmake_dev_checks only",
    ["scripts/tests/test-cmake-dev-checks.sh"],
    {"test_cmake_dev_checks", "shell_lint"},
)
expect_exact(
    "test-audit-hardening.sh -> test_audit_hardening only",
    ["scripts/tests/test-audit-hardening.sh"],
    {"test_audit_hardening", "shell_lint"},
)
expect_exact(
    "test-audit-glibc-baseline.sh -> test_audit_glibc_baseline only",
    ["scripts/tests/test-audit-glibc-baseline.sh"],
    {"test_audit_glibc_baseline", "shell_lint"},
)
expect_exact(
    "glibc-baseline build script, Dockerfile and audit -> Linux job + release dry-run (its baseline build step)",
    [
        "scripts/ci/build-linux-baseline.sh",
        "scripts/ci/audit-glibc-baseline.sh",
        "scripts/ci/linux-baseline/Dockerfile",
        "scripts/ci/linux-baseline/requirements.txt",
    ],
    {
        "ci_apple_device",
        "ci_linux",
        "ci_release_dry_run",
        "shell_lint",
        "test_audit_glibc_baseline",
    },
)
expect_exact(
    "clang-tidy config + script -> Linux + native",
    [".clang-tidy", "scripts/ci/clang-tidy.sh"],
    {"ci_linux", "ci_native", "shell_lint"},
)
expect_exact(
    "check-jni-critical.sh -> Linux + native + test_check_jni_critical",
    ["scripts/ci/check-jni-critical.sh"],
    {"ci_linux", "ci_native", "shell_lint", "test_check_jni_critical"},
)
expect_exact(
    "test-check-jni-critical.sh -> test_check_jni_critical only",
    ["scripts/tests/test-check-jni-critical.sh"],
    {"test_check_jni_critical", "shell_lint"},
)
expect_exact(
    "classify_changes.py -> Linux + test_classify_changes + the CI waiter's tests (pr_workflows.py imports it)",
    ["scripts/ci/classify_changes.py"],
    {"ci_linux", "test_classify_changes", "test_wait_pr_checks", "python_lint"},
)

# ------------------------------------------------------------------------------
# 4. Common Kotlin vs JVM/JNI/Desktop, native C++, Gradle, submodules, ci.yml
# ------------------------------------------------------------------------------
# A library main-source change compiles both samples against the checkout (ci_samples_compile, Linux), without the
# sample packaging steps (#305); a sample change packages them as before; docs alone do neither.
expect_exact(
    "library commonMain Kotlin -> Linux + macOS + docs_audit + samples_compile (no native/release/packaging)",
    ["kggml-core-api/src/commonMain/kotlin/com/donfuldauer/kggml/core/BackendConfig.kt"],
    {"ci_linux", "ci_macos", "docs_audit", "ci_samples_compile"},
)
expect_exact(
    "library jvmMain Kotlin -> samples_compile, no samples_packaging",
    ["kggml-runtime/src/jvmMain/kotlin/com/donfuldauer/kggml/runtime/JvmNativeLibraryLoader.kt"],
    {"ci_linux", "ci_macos", "ci_windows", "ci_macos_jvm", "docs_audit", "ci_samples_compile"},
)
# A source set named after a Kotlin/Native Apple target (digits included) is Apple code: macOS only, so no Linux
# sample compile either (#93).
expect_exact(
    "library source set with digits (macosArm64Main) -> macOS + docs_audit only (#93)",
    ["kggml-runtime/src/macosArm64Main/kotlin/com/donfuldauer/kggml/runtime/Platform.kt"],
    {"ci_macos", "docs_audit"},
)
expect_exact(
    "library commonTest Kotlin -> no samples_compile",
    ["kggml-core-api/src/commonTest/kotlin/com/donfuldauer/kggml/core/BackendConfigTest.kt"],
    {"ci_linux", "ci_macos"},
)
TEST_SUPPORT_MAIN = "kggml-test-support/src/commonMain/kotlin/com/donfuldauer/kggml/testing/ConcurrentLog.kt"
test_support = {k for k, v in run_classify("--paths", TEST_SUPPORT_MAIN)["outputs"].items() if v}
if "ci_samples_compile" not in test_support:
    ok("test-support main Kotlin (unpublished) -> no samples_compile")
else:
    ko("test-support main Kotlin (unpublished) -> no samples_compile", str(test_support))
sample_only = {
    k
    for k, v in run_classify(
        "--paths", "samples/kggml-showcase/src/commonMain/kotlin/com/donfuldauer/kggml/samples/showcase/App.kt"
    )["outputs"].items()
    if v
}
if "ci_samples_packaging" in sample_only and "ci_samples_compile" not in sample_only:
    ok("sample source -> samples_packaging (as before #286), not samples_compile")
else:
    ko("sample source -> samples_packaging (as before #286), not samples_compile", str(sample_only))
docs_only = {k for k, v in run_classify("--paths", "docs/RELEASING.md")["outputs"].items() if v}
if not docs_only & {"ci_samples_packaging", "ci_samples_compile"}:
    ok("docs only -> neither samples_packaging nor samples_compile")
else:
    ko("docs only -> neither samples_packaging nor samples_compile", str(docs_only))
expect_exact(
    "samples-at-tag.sh + its test -> test_samples_at_tag only (no ci.yml)",
    ["scripts/ci/samples-at-tag.sh", "scripts/tests/test-samples-at-tag.sh"],
    {"test_samples_at_tag", "shell_lint"},
)
expect_exact(
    "upload-central-bundle.sh + its test -> test_verify_release (no ci.yml)",
    ["scripts/ci/upload-central-bundle.sh", "scripts/tests/test_upload_central_bundle.py"],
    {"test_verify_release", "shell_lint", "python_lint"},
)
# Its only CI run is the Ubuntu job's sample packaging, so a change to the test alone must start that.
expect_exact(
    "test-sample-sdk.sh -> Linux + samples_packaging, which runs it",
    ["scripts/tests/test-sample-sdk.sh"],
    {"ci_apple_device", "ci_linux", "ci_samples_packaging", "shell_lint"},
)
# The Ubuntu job runs it after `./gradlew check`, so a change to the test alone must start that job.
expect_exact(
    "test-failed-tests-not-cached.sh -> Linux, which runs it",
    ["scripts/tests/test-failed-tests-not-cached.sh"],
    {"ci_linux", "shell_lint"},
)
expect_exact(
    "commonTest Kotlin only -> Linux + macOS only (drops Windows, skips native/release/packaging)",
    ["kggml-core-api/src/commonTest/kotlin/com/donfuldauer/kggml/core/BackendConfigTest.kt"],
    {"ci_linux", "ci_macos"},
)
expect_exact(
    "sample commonMain Kotlin -> Linux + macOS + samples_packaging (drops Windows, skips native/release)",
    ["samples/kggml-showcase/src/commonMain/kotlin/com/donfuldauer/kggml/samples/showcase/ShowcaseApp.kt"],
    {"ci_apple_device", "ci_linux", "ci_macos", "ci_samples_packaging"},
)
expect_exact(
    "library jvmMain / jniMain Kotlin -> all 3 platforms + macos_jvm + docs_audit + samples_compile (skips native/release/packaging)",
    [
        "kggml-runtime/src/jvmMain/kotlin/com/donfuldauer/kggml/runtime/JvmNativeLibraryLoader.kt",
        "kggml-runtime/src/jniMain/kotlin/com/donfuldauer/kggml/runtime/JniRuntimeBridge.kt",
    ],
    {"ci_linux", "ci_macos", "ci_windows", "ci_macos_jvm", "docs_audit", "ci_samples_compile"},
)
expect_exact(
    "SBOM finisher (#204) -> Linux + macOS release dry-run + its script test",
    ["scripts/ci/sbom.py"],
    {"ci_apple_device", "ci_linux", "ci_macos", "ci_release_dry_run", "python_lint", "test_sbom"},
)
expect_exact(
    "device benchmark tooling and data (#315) -> no ci.yml platform, only the aggregator test",
    [
        "scripts/bench/aggregate_profiles.py",
        "kggml-benchmark/results/s22-full/report.json",
        "kggml-runtime/profiles/device-profiles.json",
        ".sauce/espresso.yml",
    ],
    {"test_aggregate_profiles", "python_lint"},
)
expect_exact(
    "benchmark model manifest (#288) -> license audit + the benchmark driver test, no ci.yml platform",
    ["benchmarks/models.json"],
    {"license_audit", "test_benchmark"},
)
expect_exact(
    "benchmark driver and its tests (#288) -> their script test + linters, no ci.yml platform",
    ["scripts/ci/benchmark.py", "scripts/tests/test-benchmark.sh", "scripts/tests/test_benchmark.py"],
    {"test_benchmark", "shell_lint", "python_lint"},
)
expect_exact(
    "benchmarks/README.md (#288) stays docs-markdown",
    ["benchmarks/README.md"],
    {"docs_audit"},
)
expect_exact(
    ":benchmarks Kotlin and Gradle files (#288) -> Linux only (`check` compiles it and runs its jvmTest)",
    [
        "benchmarks/build.gradle.kts",
        "benchmarks/src/commonMain/kotlin/com/donfuldauer/kggml/benchmarks/BenchmarkRunner.kt",
        "benchmarks/src/jvmMain/kotlin/com/donfuldauer/kggml/benchmarks/BenchmarkMain.kt",
        "benchmarks/src/androidDeviceTest/kotlin/com/donfuldauer/kggml/benchmarks/AndroidBenchmarkTest.kt",
    ],
    {"ci_linux"},
)
expect_exact(
    "benchmarks.yml (#288) -> workflow audit + the CI waiter's trigger tests, no ci.yml platform",
    [".github/workflows/benchmarks.yml"],
    {"workflow_audit", "test_wait_pr_checks"},
)
expect_exact(
    "OSV submodule lookup (#204) -> its script test only",
    ["scripts/ci/osv_scan.py", "scripts/ci/osv-scan.sh", "scripts/tests/test-osv-scan.sh"],
    {"test_osv_scan", "shell_lint", "python_lint"},
)
expect_exact(
    "native size report + budgets (#450) -> Linux + native (the Android build runs it) + its test",
    ["scripts/ci/native-size-report.sh", "scripts/ci/native_size_report.py", "scripts/ci/native-size-budget.txt"],
    {"ci_linux", "ci_native", "python_lint", "shell_lint", "test_native_size_report"},
)
expect_exact(
    "Android Lint script (#204) -> Linux only",
    ["scripts/ci/android-lint.sh"],
    {"ci_linux", "shell_lint"},
)
expect_exact(
    "architecture-tests Kotlin (Konsist, #204) -> Linux only",
    ["architecture-tests/src/jvmTest/kotlin/com/donfuldauer/kggml/architecture/ArchitectureTest.kt"],
    {"ci_linux"},
)
expect_exact(
    "integration-tests Kotlin -> all 3 platforms + macos_jvm (skips native/release/packaging)",
    ["integration-tests/src/jvmTest/kotlin/com/donfuldauer/kggml/integration/EngineCoexistenceTest.kt"],
    {"ci_linux", "ci_macos", "ci_windows", "ci_macos_jvm"},
)
expect_exact(
    "sample desktopMain Kotlin -> all 3 platforms + macos_jvm + samples_packaging (skips native/release)",
    ["samples/kggml-showcase/src/desktopMain/kotlin/com/donfuldauer/kggml/samples/showcase/Main.kt"],
    {"ci_apple_device", "ci_linux", "ci_macos", "ci_macos_jvm", "ci_samples_packaging", "ci_windows"},
)
expect_exact(
    "native C++ source edit -> all 3 platforms + native + macos_jvm (skips release_dry_run)",
    ["kggml-diffusion/native/src/kggml_diffusion.cpp"],
    {"ci_linux", "ci_macos", "ci_macos_jvm", "ci_native", "ci_windows", "format_audit"},
)
expect_exact(
    "core CMakeLists.txt + ggml submodule -> all 3 platforms + native + macos_jvm + license_audit",
    ["kggml-runtime/native/CMakeLists.txt", "kggml-runtime/native/third_party/ggml"],
    {
        "ci_linux",
        "ci_macos",
        "ci_macos_jvm",
        "ci_native",
        "ci_windows",
        "format_audit",
        "license_audit",
    },
)
expect_exact(
    "shared native CMake include (kggml-common.cmake, #137) -> all 3 platforms + native + macos_jvm + license_audit",
    ["kggml-runtime/native/cmake/kggml-common.cmake"],
    {
        "ci_linux",
        "ci_macos",
        "ci_macos_jvm",
        "ci_native",
        "ci_windows",
        "format_audit",
        "license_audit",
        "test_native_werror",
    },
)
expect_exact(
    "CMake formatter check, its pin and test (#204) -> format_audit only",
    [
        ".gersemirc",
        "scripts/ci/check-cmake-format.sh",
        "scripts/ci/requirements-cmake-format.txt",
        "scripts/tests/test-check-cmake-format.sh",
    ],
    {"format_audit", "shell_lint"},
)
expect_exact(
    "test-native-werror.sh -> test_native_werror only",
    ["scripts/tests/test-native-werror.sh"],
    {"test_native_werror", "shell_lint"},
)
expect_exact(
    "build-logic Kotlin convention plugin -> all 3 platforms + macos_jvm + release_dry_run (skips native)",
    ["build-logic/convention/src/main/kotlin/com/donfuldauer/kggml/buildlogic/KggmlPublishingPlugin.kt"],
    {"ci_apple_device", "ci_linux", "ci_macos", "ci_macos_jvm", "ci_release_dry_run", "ci_windows"},
)
expect_exact(
    "kggml-bom/build.gradle.kts + gradle.properties -> all 3 platforms + macos_jvm + release_dry_run + docs_audit",
    ["kggml-bom/build.gradle.kts", "gradle.properties"],
    {"ci_apple_device", "ci_linux", "ci_macos", "ci_macos_jvm", "ci_release_dry_run", "ci_windows", "docs_audit"},
)
expect_exact(
    "root version catalog -> all 3 platforms + macos_jvm + release_dry_run + docs_audit (README versions)",
    ["gradle/libs.versions.toml"],
    {"ci_linux", "ci_macos", "ci_macos_jvm", "ci_windows", "docs_audit"},
)
expect_exact(
    "sample build.gradle.kts only -> all 3 platforms + macos_jvm + samples_packaging (skips release_dry_run & native)",
    ["samples/kggml-showcase/build.gradle.kts"],
    {"ci_apple_device", "ci_linux", "ci_macos", "ci_macos_jvm", "ci_samples_packaging", "ci_windows"},
)
expect_exact(
    "standalone sample version catalog & wrapper -> all 3 platforms + macos_jvm + samples_packaging + license_audit (skips release_dry_run)",
    [
        "samples/kggml-showcase/gradle/libs.versions.toml",
        "samples/kggml-showcase/gradle/wrapper/gradle-wrapper.jar",
        "samples/whisper-only-minimal/gradlew",
    ],
    {
        "ci_apple_device",
        "ci_linux",
        "ci_macos",
        "ci_macos_jvm",
        "ci_samples_packaging",
        "ci_windows",
        "license_audit",
    },
)
expect_exact(
    "standalone sample Xcode Kotlin script -> macos + samples_packaging only",
    ["samples/kggml-showcase/iosApp/scripts/xcode-kotlin-framework.sh"],
    {"ci_apple_device", "ci_macos", "ci_samples_packaging", "shell_lint"},
)
expect_exact(
    "ci.yml edit -> all 3 platforms + all CI step flags + workflow_audit + test_classify_changes",
    [".github/workflows/ci.yml"],
    {
        "ci_apple_device",
        "ci_linux",
        "ci_macos",
        "ci_macos_jvm",
        "ci_native",
        "ci_release_dry_run",
        "ci_samples_packaging",
        "ci_vulkan_desktop",
        "ci_windows",
        "test_classify_changes",
        "test_wait_pr_checks",
        "workflow_audit",
    },
)
expect_exact(
    "composite action (.github/actions/) -> all 3 platforms + all CI step flags + workflow_audit",
    [".github/actions/setup-jdk/action.yml"],
    {
        "ci_apple_device",
        "ci_linux",
        "ci_macos",
        "ci_macos_jvm",
        "ci_native",
        "ci_release_dry_run",
        "ci_samples_packaging",
        "ci_vulkan_desktop",
        "ci_windows",
        "workflow_audit",
    },
)
expect_exact(
    "audit-apple-single-ggml.sh -> macOS + native + its script test (#285)",
    ["scripts/ci/audit-apple-single-ggml.sh"],
    {"ci_macos", "ci_macos_jvm", "ci_native", "shell_lint", "test_audit_apple_single_ggml"},
)
expect_exact(
    "test-audit-apple-single-ggml.sh -> its script test only",
    ["scripts/tests/test-audit-apple-single-ggml.sh"],
    {"test_audit_apple_single_ggml", "shell_lint"},
)
expect_exact(
    "Apple static-library helpers (#285) -> macOS + native",
    ["kggml-runtime/native/scripts/apple-static-lib.sh", "kggml-runtime/native/cmake/kggml-prelink-apple.sh",
     "scripts/ios/build-apple-static.sh"],
    {"ci_macos", "ci_macos_jvm", "ci_native", "shell_lint"},
)
expect_exact(
    "scripts/audit-binary-symbols.sh -> test_audit_binary_symbols only (one-off local script, not ci.yml)",
    ["scripts/audit-binary-symbols.sh"],
    {"test_audit_binary_symbols", "shell_lint"},
)
expect_exact(
    "scripts/ci/audit-minimal-sample.sh -> one-off local script only (no CI platforms)",
    ["scripts/ci/audit-minimal-sample.sh"],
    {"shell_lint"},
)

# ------------------------------------------------------------------------------
# 5. Deletions, binaries, unknown fail-safe, --all, native_cache_key
# ------------------------------------------------------------------------------
expect_exact(
    "deleted native C++ file triggers native + docs_audit (links) + license_audit (NOTICE fixtures)",
    ["D\tkggml-whisper/native/tests/tiny_model.cpp"],
    {
        "ci_linux",
        "ci_macos",
        "ci_macos_jvm",
        "ci_native",
        "ci_windows",
        "docs_audit",
        "format_audit",
        "license_audit",
    },
)
expect_exact(
    "added binary file triggers license_audit even with non-standard extension",
    ["A\tdocs/diagram.svgz\tbinary"],
    {"license_audit"},
)
expect_exact(
    "unknown/unclassified file fails safe (all 3 CI platforms + all step flags + license_audit + docs_audit)",
    ["A\tsome-unknown-top-level.xyz"],
    {
        "ci_apple_device",
        "ci_linux",
        "ci_macos",
        "ci_macos_jvm",
        "ci_native",
        "ci_release_dry_run",
        "ci_samples_packaging",
        "ci_vulkan_desktop",
        "ci_windows",
        "docs_audit",
        "format_audit",
        "license_audit",
        "python_lint",
        "shell_lint",
    },
)

expect_exact(
    "first-party C/C++/ObjC++ sources in src/jni/include/tests/shared trigger format_audit",
    [
        "kggml-whisper/native/src/guard.hpp",
        "kggml-llama/native/jni/kggml_llama_jni.cpp",
        "kggml-runtime/native/include/kggml_runtime.h",
        "kggml-diffusion/native/tests/test_errors.cpp",
        "kggml-runtime/native/shared/include/kggml/jni_pinned_array.hpp",
    ],
    {"ci_linux", "ci_macos", "ci_macos_jvm", "ci_native", "ci_windows", "format_audit"},
)
expect_exact(
    "third_party/ C/C++ sources never trigger format_audit",
    ["kggml-runtime/native/third_party/ggml/src/ggml.c"],
    {"ci_linux", "ci_macos", "ci_macos_jvm", "ci_native", "ci_windows", "license_audit"},
)
expect_exact(
    ".clang-format / .git-blame-ignore-revs / check-clang-format.sh -> format_audit only (no ci.yml)",
    [".clang-format", ".git-blame-ignore-revs", "scripts/ci/check-clang-format.sh", "scripts/tests/test-check-clang-format.sh"],
    {"format_audit", "shell_lint"},
)

expect_exact(
    ".shellcheckrc / lint-shell.sh / its pins, venv installer and test -> shell_lint (+ workflow_audit: actionlint runs"
    " that ShellCheck on run: blocks; no ci.yml)",
    [
        ".shellcheckrc",
        "scripts/ci/lint-shell.sh",
        "scripts/ci/requirements-shell-lint.txt",
        "scripts/ci/setup/shell-lint-venv.sh",
        "scripts/tests/test-lint-shell.sh",
    ],
    {"shell_lint", "workflow_audit"},
)
expect_exact(
    "test-lint-shell.sh alone -> shell_lint only",
    ["scripts/tests/test-lint-shell.sh"],
    {"shell_lint"},
)
expect_exact(
    "actionlint/zizmor configs -> workflow_audit only (no ci.yml)",
    [".github/actionlint.yaml", ".github/zizmor.yml"],
    {"workflow_audit"},
)
expect_exact(
    "lint-workflows.sh / its pins, venv installer and test -> workflow_audit (+ shell_lint for scripts; no ci.yml)",
    [
        "scripts/ci/lint-workflows.sh",
        "scripts/ci/requirements-workflow-lint.txt",
        "scripts/ci/setup/workflow-lint-venv.sh",
        "scripts/tests/test-lint-workflows.sh",
    ],
    {"workflow_audit", "shell_lint"},
)
expect_exact(
    "requirements-workflow-lint.txt alone -> workflow_audit only",
    ["scripts/ci/requirements-workflow-lint.txt"],
    {"workflow_audit"},
)
expect_exact(
    "Ruff/mypy configs -> python_lint only (no ci.yml)",
    ["ruff.toml", "mypy.ini"],
    {"python_lint"},
)
expect_exact(
    "lint-python.sh / its pins, venv installer and test -> python_lint (+ shell_lint for scripts; no ci.yml)",
    [
        "scripts/ci/lint-python.sh",
        "scripts/ci/requirements-python-lint.txt",
        "scripts/ci/setup/python-lint-venv.sh",
        "scripts/tests/test-lint-python.sh",
    ],
    {"python_lint", "shell_lint"},
)
expect_exact(
    "requirements-python-lint.txt alone -> python_lint only",
    ["scripts/ci/requirements-python-lint.txt"],
    {"python_lint"},
)
expect_exact(
    "drift_audit.py and its unit test -> test_wait_pr_checks (+ python_lint), no ci.yml",
    ["scripts/ci/drift_audit.py", "scripts/tests/test_drift_audit.py"],
    {"test_wait_pr_checks", "python_lint"},
)
expect_exact(
    "third_party/ Python scripts never trigger python_lint",
    ["kggml-llama/native/third_party/llama.cpp/convert_hf_to_gguf.py"],
    {"ci_linux", "ci_macos", "ci_macos_jvm", "ci_native", "ci_windows", "license_audit"},
)
expect_exact(
    "git hooks without an extension trigger shell_lint",
    [".githooks/commit-msg"],
    {"shell_lint"},
)
expect_exact(
    "third_party/ shell scripts never trigger shell_lint",
    ["kggml-llama/native/third_party/llama.cpp/scripts/sync-ggml.sh"],
    {"ci_linux", "ci_macos", "ci_macos_jvm", "ci_native", "ci_windows", "license_audit"},
)
expect_exact(
    "CI tiers: a Kotlin-side change in the Vulkan add-on does not run the desktop Vulkan steps",
    ["kggml-runtime-vulkan/build.gradle.kts"],
    {"ci_linux", "ci_macos", "ci_macos_jvm", "ci_windows"},
)
expect_exact(
    "CI tiers: a Gradle build file no longer runs the release dry-run or sample packaging on a pull request",
    ["build.gradle.kts"],
    {"ci_linux", "ci_macos", "ci_macos_jvm", "ci_windows"},
)

all_report = run_classify("--all")
if all(all_report["outputs"].values()) and len(all_report["native_cache_key"]) == 16 and all(
    c in "0123456789abcdef" for c in all_report["native_cache_key"]
):
    ok(f"--all enables every output key and emits 16-char native_cache_key ({all_report['native_cache_key']})")
else:
    ko("--all enables every output key and native_cache_key", str(all_report))

# ------------------------------------------------------------------------------
# 6. Real git diff (--base / --head) + --github-output + --summary + native_cache_key stability
# ------------------------------------------------------------------------------
repo = work / "git-repo"
repo.mkdir()
git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)
git("init", "-q")
git("config", "user.name", "Test")
git("config", "user.email", "test@example.com")
(repo / "docs").mkdir()
(repo / "docs" / "a.md").write_text("# A\n", encoding="utf-8")
(repo / "samples" / "app" / "iosApp").mkdir(parents=True)
(repo / "samples" / "app" / "iosApp" / "App.swift").write_text("// swift\n", encoding="utf-8")
(repo / "kggml-runtime" / "native").mkdir(parents=True)
(repo / "kggml-runtime" / "native" / "CMakeLists.txt").write_text("# cmake v1\n", encoding="utf-8")
(repo / "kggml-runtime" / "native" / "README.md").write_text("# readme v1\n", encoding="utf-8")
(repo / "gradle.properties").write_text("VERSION_NAME=0.1.0\n", encoding="utf-8")
git("add", "-A")
git("commit", "-q", "-m", "base")
base_sha = git("rev-parse", "HEAD").stdout.strip()
key_v1 = run_classify("--repo", str(repo), "--all")["native_cache_key"]

git("checkout", "-q", "-b", "feat")
(repo / "samples" / "app" / "iosApp" / "App.swift").write_text("// updated\n", encoding="utf-8")
(repo / "kggml-runtime" / "native" / "README.md").write_text("# readme v2\n", encoding="utf-8")
git("rm", "-q", "docs/a.md")
(repo / "docs").mkdir(exist_ok=True)
(repo / "docs" / "blob.dat").write_bytes(b"\x00\x01\x02\xff\xfe")
git("add", "-A")
git("commit", "-q", "-m", "pr change")
head_sha = git("rev-parse", "HEAD").stdout.strip()

gh_out = work / "github_output"
gh_sum = work / "github_summary.md"
diff_proc = subprocess.run(
    [
        sys.executable,
        str(classifier),
        "--repo",
        str(repo),
        "--base",
        base_sha,
        "--head",
        head_sha,
        "--github-output",
        str(gh_out),
        "--summary",
        str(gh_sum),
        "--json",
    ],
    check=True,
    capture_output=True,
    text=True,
)
diff_report = json.loads(diff_proc.stdout)
expected_diff = {"ci_macos", "ci_any", "ci_samples_packaging", "ci_apple_device", "docs_audit", "license_audit"}
actual_diff = {k for k, v in diff_report["outputs"].items() if v}
key_v2 = diff_report["native_cache_key"]
gh_out_text = gh_out.read_text()
gh_sum_text = gh_sum.read_text()
if (
    actual_diff == expected_diff
    and key_v2 == key_v1
    and f"native_cache_key={key_v2}" in gh_out_text
    and "ci_macos=true" in gh_out_text
    and "App.swift" in gh_sum_text
    and key_v2 in gh_sum_text
):
    ok("real git diff (--base/--head) detects iOS edit + deletion + binary; native README edit preserves native_cache_key")
else:
    ko(
        "real git diff",
        f"expected={sorted(expected_diff)} actual={sorted(actual_diff)} key_v1={key_v1} key_v2={key_v2}",
    )

# Modifying a real native CMake file MUST change native_cache_key.
(repo / "kggml-runtime" / "native" / "CMakeLists.txt").write_text("# cmake v2\n", encoding="utf-8")
git("add", "-A")
git("commit", "-q", "-m", "native change")
key_v3 = run_classify("--repo", str(repo), "--all")["native_cache_key"]
if key_v3 != key_v1 and len(key_v3) == 16:
    ok(f"native CMakeLists.txt change rotates native_cache_key ({key_v1} -> {key_v3})")
else:
    ko("native CMakeLists.txt change rotates native_cache_key", f"key_v1={key_v1} key_v3={key_v3}")

# Modifying gradle.properties (VERSION_NAME embedded by kggml-version.cmake) MUST also rotate native_cache_key.
(repo / "gradle.properties").write_text("VERSION_NAME=0.2.0\n", encoding="utf-8")
git("add", "-A")
git("commit", "-q", "-m", "version bump")
key_v4 = run_classify("--repo", str(repo), "--all")["native_cache_key"]
if key_v4 != key_v3 and key_v4 != key_v1 and len(key_v4) == 16:
    ok(f"gradle.properties VERSION_NAME bump rotates native_cache_key ({key_v3} -> {key_v4})")
else:
    ko("gradle.properties VERSION_NAME bump rotates native_cache_key", f"key_v3={key_v3} key_v4={key_v4}")

# ci.yml: an edit confined to trigger-only lines (on.pull_request.paths, e.g. excluding a new non-CI script;
# on.schedule; on.workflow_dispatch; comments inside on:) runs no platform job; any other edit, even next to them
# (on.pull_request.types, a job), keeps the full fail-safe matrix.
CI_YML = """name: CI

on:
  pull_request:
    types: [opened, synchronize]
    paths:
      # all files, minus docs
      - "**"
      - "!docs/**"
  schedule:
    # nightly
    - cron: "0 7 * * *"
  workflow_dispatch:

jobs:
  linux:
    runs-on: ubuntu-latest
    steps:
      - run: echo build
"""
(repo / ".github" / "workflows").mkdir(parents=True)
(repo / ".github" / "workflows" / "ci.yml").write_text(CI_YML, encoding="utf-8")
git("add", "-A")
git("commit", "-q", "-m", "ci.yml")
ci_base = git("rev-parse", "HEAD").stdout.strip()


def classify_ci_edit(new_text: str) -> tuple[str, set[str]]:
    git("checkout", "-q", "--detach", ci_base)
    (repo / ".github" / "workflows" / "ci.yml").write_text(new_text, encoding="utf-8")
    git("commit", "-q", "-am", "edit ci.yml")
    head = git("rev-parse", "HEAD").stdout.strip()
    report = run_classify("--repo", str(repo), "--base", ci_base, "--head", head)
    category = next(f["category"] for f in report["files"] if f["path"] == ".github/workflows/ci.yml")
    return category, {k for k, v in report["outputs"].items() if v}


paths_only = CI_YML.replace('      - "!docs/**"\n', '      - "!docs/**"\n      # helper scripts\n      - "!scripts/x.sh"\n')
category, outputs = classify_ci_edit(paths_only)
expected_paths_only = {"workflow_audit", "test_classify_changes", "test_wait_pr_checks", "script_tests"}
if category == "workflow-ci-triggers" and outputs == expected_paths_only:
    ok("ci.yml edit confined to on.pull_request.paths runs no platform job (classifier tests + workflow audit only)")
else:
    ko("ci.yml paths-only edit", f"category={category} outputs={sorted(outputs)}")

for name, edited in (
    ("the nightly cron", CI_YML.replace('"0 7 * * *"', '"17 7 * * *"')),
    ("the schedule comment", CI_YML.replace("    # nightly\n", "    # nightly, off minute 0\n    # (delays)\n")),
    ("a second schedule entry", CI_YML.replace('"0 7 * * *"\n', '"0 7 * * *"\n    - cron: "0 19 * * *"\n')),
    ("the removed schedule", CI_YML.replace('  schedule:\n    # nightly\n    - cron: "0 7 * * *"\n', "")),
    (
        "workflow_dispatch inputs",
        CI_YML.replace("  workflow_dispatch:\n", "  workflow_dispatch:  # by hand\n    inputs:\n      x:\n        type: string\n"),
    ),
    ("a comment under pull_request", CI_YML.replace("    types:", "    # which events\n    types:")),
    ("paths, cron and comment together", paths_only.replace('"0 7 * * *"', '"17 7 * * *"')),
):
    category, outputs = classify_ci_edit(edited)
    if category == "workflow-ci-triggers" and outputs == expected_paths_only:
        ok(f"ci.yml edit to {name} runs no platform job")
    else:
        ko(f"ci.yml edit to {name}", f"category={category} outputs={sorted(outputs)}")

for name, edited in (
    ("a job step", CI_YML.replace("echo build", "echo build2")),
    ("the trigger types next to the filter", CI_YML.replace("[opened, synchronize]", "[opened]")),
    ("a paths edit plus a job edit", paths_only.replace("ubuntu-latest", "ubuntu-24.04")),
    ("a cron edit plus a job edit", CI_YML.replace('"0 7 * * *"', '"17 7 * * *"').replace("echo build", "echo b2")),
    ("a comment outside on:", CI_YML.replace("jobs:\n", "# jobs\njobs:\n")),
    ("a new push trigger", CI_YML.replace("  workflow_dispatch:\n", "  workflow_dispatch:\n  push:\n")),
):
    category, outputs = classify_ci_edit(edited)
    full = {"ci_linux", "ci_macos", "ci_windows", "ci_native", "ci_release_dry_run", "ci_samples_packaging"}
    if category == "workflow-ci" and full <= outputs:
        ok(f"ci.yml edit to {name} keeps the full matrix")
    else:
        ko(f"ci.yml edit to {name}", f"category={category} outputs={sorted(outputs)}")

if run_classify("--paths", ".github/workflows/ci.yml")["files"][0]["category"] == "workflow-ci":
    ok("ci.yml without a git base (--paths) keeps the full matrix (fail-safe)")
else:
    ko("ci.yml --paths fail-safe")

# ------------------------------------------------------------------------------
# 7. Negative --verify-repo checks (unclassified file, ci.yml paths drift, output typo)
# ------------------------------------------------------------------------------
def make_verify_repo(name: str, extra_files: dict[str, str], ci_yml: str) -> Path:
    d = work / name
    (d / ".github" / "workflows").mkdir(parents=True)
    subprocess.run(["git", "-C", str(d), "init", "-q"], check=True)
    (d / ".github" / "workflows" / "ci.yml").write_text(ci_yml, encoding="utf-8")
    (d / "README.md").write_text("# Hi\n", encoding="utf-8")
    for rel, content in extra_files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(d), "add", "-A"], check=True)
    return d


clean_ci = """on:
  pull_request:
    paths:
      - "**/*.kt"
      - ".github/workflows/ci.yml"
jobs:
  linux:
    if: ${{ needs.classify.outputs.ci_linux == 'true' }}
"""
r_unclassified = make_verify_repo("neg-unclassified", {"mystery.foo": "x"}, clean_ci)
if subprocess.run([sys.executable, str(classifier), "--verify-repo", "--repo", str(r_unclassified)], capture_output=True).returncode != 0:
    ok("--verify-repo rejects unclassified tracked file")
else:
    ko("--verify-repo rejects unclassified tracked file")

r_drift = make_verify_repo("neg-drift", {"kggml-core-api/src/commonMain/Foo.kt": "class Foo"}, """on:
  pull_request:
    paths:
      - ".github/workflows/ci.yml"
""")
if subprocess.run([sys.executable, str(classifier), "--verify-repo", "--repo", str(r_drift)], capture_output=True).returncode != 0:
    ok("--verify-repo rejects ci.yml paths missing a buildable file")
else:
    ko("--verify-repo rejects ci.yml paths missing a buildable file")

r_typo = make_verify_repo("neg-typo", {}, """on:
  pull_request:
    paths:
      - ".github/workflows/ci.yml"
jobs:
  linux:
    if: ${{ needs.classify.outputs.ci_linx == 'true' }}
""")
if subprocess.run([sys.executable, str(classifier), "--verify-repo", "--repo", str(r_typo)], capture_output=True).returncode != 0:
    ok("--verify-repo rejects unknown classify output reference in workflow")
else:
    ko("--verify-repo rejects unknown classify output reference in workflow")

# Unknown top-level files must still trigger ci.yml at the workflow level so classify can fail safe.
sys.path.insert(0, str(classifier.parent))
import classify_changes as cc

ci_paths = cc.extract_pull_request_paths(repo_root / ".github" / "workflows" / "ci.yml")
if cc.matches_gha_paths("some-unknown-top-level.xyz", ci_paths) and not cc.matches_gha_paths("docs/RELEASING.md", ci_paths):
    ok("ci.yml on.pull_request.paths lets unknown paths reach classify while skipping docs")
else:
    ko("ci.yml on.pull_request.paths unknown-path fallback")

# Non-ASCII filenames must not be quoted by git ls-files in --verify-repo.
r_unicode = make_verify_repo(
    "unicode-md",
    {"docs/café.md": "# Café\n"},
    """on:
  pull_request:
    paths:
      - "**"
      - "!**/*.md"
      - "!docs/**"
""",
)
if subprocess.run([sys.executable, str(classifier), "--verify-repo", "--repo", str(r_unicode)], capture_output=True).returncode == 0:
    ok("--verify-repo handles non-ASCII tracked filenames via git ls-files -z")
else:
    ko("--verify-repo handles non-ASCII tracked filenames via git ls-files -z")

# ------------------------------------------------------------------------------
# 8. Module scoping (apple_test_modules, macos_test_modules, native_modules) and the unpublished benchmark harness
# ------------------------------------------------------------------------------
ENGINES_AND_RUNTIME = (
    ":kggml-diffusion :kggml-diffusion-tokenizer-mistral :kggml-diffusion-tokenizer-qwen :kggml-diffusion-tokenizer-t5 "
    ":kggml-diffusion-tokenizer-umt5 :kggml-llama :kggml-llama-agent :kggml-llama-multimodal :kggml-runtime :kggml-runtime-opencl "
    ":kggml-runtime-vulkan :kggml-test-support :kggml-transcribe :kggml-transcribe-fastconformer :kggml-upscaler :kggml-whisper"
)
DIFFUSION_NATIVE = (
    ":kggml-diffusion :kggml-diffusion-tokenizer-mistral :kggml-diffusion-tokenizer-qwen :kggml-diffusion-tokenizer-t5 "
    ":kggml-diffusion-tokenizer-umt5 :kggml-upscaler"
)
scope_cases = [
    # (name, paths, apple_test_modules, macos_test_modules, native_modules)
    ("llama commonMain: llama's iOS simulator tests only", ["kggml-llama/src/commonMain/kotlin/A.kt"], ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal", "", ""),
    ("llama appleMain: llama's iOS + macOS tests", ["kggml-llama/src/appleMain/kotlin/A.kt"], ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal", ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal", ""),
    ("llama native: llama's Apple tests and native build", ["kggml-llama/native/src/kggml_llama.cpp"], ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal", ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal", "llama"),
    ("llama cinterop .def scopes to llama", ["kggml-llama/src/nativeInterop/cinterop/kggml_llama.def"], ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal", ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal", ""),
    ("llama klib ABI dump scopes to llama", ["kggml-llama/api/kggml-llama.klib.api"], ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal", "", ""),
    ("runtime commonMain: runtime and its dependents", ["kggml-runtime/src/commonMain/kotlin/A.kt"], ENGINES_AND_RUNTIME, "", ""),
    ("runtime native: every native module", ["kggml-runtime/native/src/x.cpp"], ENGINES_AND_RUNTIME, ENGINES_AND_RUNTIME, "all"),
    ("core-api: every Apple project but the benchmark", ["kggml-core-api/src/commonMain/kotlin/A.kt"],
     ":kggml-audio :kggml-core-api :kggml-diffusion :kggml-diffusion-tokenizer-mistral :kggml-diffusion-tokenizer-qwen :kggml-diffusion-tokenizer-t5 :kggml-diffusion-tokenizer-umt5 "
     ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal :kggml-model-manager :kggml-runtime "
     ":kggml-runtime-opencl :kggml-runtime-vulkan :kggml-test-support :kggml-transcribe :kggml-transcribe-fastconformer :kggml-upscaler :kggml-whisper", "", ""),
    ("test-support: the engines", ["kggml-test-support/src/commonMain/kotlin/A.kt"],
     ":kggml-diffusion :kggml-diffusion-tokenizer-mistral :kggml-diffusion-tokenizer-qwen :kggml-diffusion-tokenizer-t5 :kggml-diffusion-tokenizer-umt5 "
     ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal :kggml-test-support :kggml-transcribe :kggml-transcribe-fastconformer :kggml-upscaler :kggml-whisper", "", ""),
    # #292: :kggml-upscaler builds from kggml-diffusion/native's submodule and scripts (as the tokenizer add-ons, #450).
    ("diffusion native: diffusion, its add-ons and the upscaler", ["kggml-diffusion/native/cmake/kggml-sd-patch.cmake"],
     DIFFUSION_NATIVE, DIFFUSION_NATIVE, "diffusion upscaler"),
    ("upscaler native: the upscaler only", ["kggml-upscaler/native/src/kggml_upscaler.cpp"],
     ":kggml-upscaler", ":kggml-upscaler", "upscaler"),
    # #402: :kggml-transcribe builds from its own transcribe.cpp submodule (and its FastConformer add-on's library, #403).
    ("transcribe native: the transcribe engine and its add-on", ["kggml-transcribe/native/src/kggml_transcribe.cpp"],
     ":kggml-transcribe :kggml-transcribe-fastconformer", ":kggml-transcribe :kggml-transcribe-fastconformer", "transcribe"),
    ("two engines union", ["kggml-llama/src/commonTest/kotlin/A.kt", "kggml-whisper/src/iosTest/kotlin/B.kt"],
     ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal :kggml-whisper", "", ""),
    ("opencl native: OpenCL only on Android", ["kggml-runtime-opencl/native/src/x.cpp"], "", "", "opencl"),
    ("vulkan + whisper native", ["kggml-runtime-vulkan/native/src/x.cpp", "kggml-whisper/native/src/w.cpp"],
     ":kggml-whisper", ":kggml-whisper", "vulkan whisper"),
    ("jniMain: no Apple test", ["kggml-llama/src/jniMain/kotlin/A.kt"], "", "", ""),
    ("module build file: everything", ["kggml-llama/build.gradle.kts"], "all", "all", ""),
    ("root Gradle file: everything", ["build.gradle.kts"], "all", "all", ""),
    ("ci.yml: everything", [".github/workflows/ci.yml"], "all", "all", "all"),
    ("unclassified file: everything", ["mystery/file.xyz"], "all", "all", "all"),
    ("engine native plus a CI setup script: all native", ["kggml-llama/native/src/a.cpp", "scripts/ci/setup/linux.sh"],
     ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal", ":kggml-llama :kggml-llama-agent :kggml-llama-multimodal", "all"),
    ("benchmark iosMain: the benchmark only", ["kggml-benchmark/src/iosMain/kotlin/A.kt"], ":kggml-benchmark", "", ""),
    ("benchmark commonMain: no Apple test", ["kggml-benchmark/src/commonMain/kotlin/A.kt"], "", "", ""),
    ("docs only: nothing", ["README.md"], "", "", ""),
]
for name, paths, apple, macos, native in scope_cases:
    report = run_classify("--paths", *paths)
    actual = (report["apple_test_modules"], report["macos_test_modules"], report["native_modules"])
    if actual == (apple, macos, native):
        ok(f"scope: {name}")
    else:
        ko(f"scope: {name}", f"expected={(apple, macos, native)} actual={actual}")

all_scopes = run_classify("--all")
if (all_scopes["apple_test_modules"], all_scopes["macos_test_modules"], all_scopes["native_modules"]) == ("all",) * 3:
    ok("scope: --all scopes every module")
else:
    ko("scope: --all scopes every module", str(all_scopes))

expect_exact(
    "benchmark harness commonMain: Linux only, no macOS job and no sample compile",
    ["kggml-benchmark/src/commonMain/kotlin/com/donfuldauer/kggml/benchmark/Accuracy.kt"],
    {"ci_linux", "docs_audit"},
)
expect_exact(
    "benchmark harness jvmMain: Linux only (not every desktop OS)",
    ["kggml-benchmark/src/jvmMain/kotlin/com/donfuldauer/kggml/benchmark/Jvm.kt"],
    {"ci_linux", "docs_audit"},
)
expect_exact(
    "benchmark app androidTest: Linux only",
    ["kggml-benchmark-app/src/androidTest/kotlin/com/donfuldauer/kggml/benchmark/app/AndroidBenchmarkTest.kt"],
    {"ci_linux"},
)
expect_exact(
    "JVM ABI dump alone: no macOS job (Linux `check` covers it)",
    ["kggml-llama/api/jvm/kggml-llama.api"],
    {"ci_linux"},
)
gh_out_scope = work / "scope-gh-output.txt"
subprocess.run(
    [sys.executable, str(classifier), "--paths", "kggml-llama/native/src/a.cpp", "--github-output", str(gh_out_scope)],
    check=True,
    capture_output=True,
)
scope_text = gh_out_scope.read_text(encoding="utf-8")
if all(
    line in scope_text.splitlines()
    for line in ("apple_test_modules=:kggml-llama :kggml-llama-agent :kggml-llama-multimodal", "macos_test_modules=:kggml-llama :kggml-llama-agent :kggml-llama-multimodal", "native_modules=llama")
):
    ok("--github-output writes the module scopes")
else:
    ko("--github-output writes the module scopes", scope_text)

# --local (./scripts/ci-local.sh): a ci.yml edit runs no platform step, but keeps its workflow and script checks.
local_ci = run_classify("--local", "--paths", ".github/workflows/ci.yml")
local_true = {k for k, v in local_ci["outputs"].items() if v}
if local_true == {"workflow_audit", "script_tests", "test_wait_pr_checks", "test_classify_changes"} and (
    local_ci["native_modules"],
    local_ci["apple_test_modules"],
) == ("", ""):
    ok("--local: ci.yml alone runs only the workflow audit and the script tests that read it")
else:
    ko("--local: ci.yml alone", f"{sorted(local_true)} {local_ci['native_modules']!r}")
local_mixed = run_classify("--local", "--paths", ".github/workflows/ci.yml", "kggml-llama/native/src/a.cpp")
if local_mixed["outputs"]["ci_native"] and local_mixed["native_modules"] == "llama":
    ok("--local: ci.yml does not widen another file's native scope")
else:
    ko("--local: ci.yml with llama native", f"{local_mixed['native_modules']!r}")
pr_ci = run_classify("--paths", ".github/workflows/ci.yml")
if pr_ci["outputs"]["ci_native"] and pr_ci["native_modules"] == "all":
    ok("without --local ci.yml still fails safe to every step (pull request CI)")
else:
    ko("without --local ci.yml fails safe", str(pr_ci["outputs"]))

# --verify-repo: native-cache.yml's push paths must equal NATIVE_CACHE_TREE_PATHS, and every kggml-* project is mapped.
good_cache_paths = "".join(
    f'      - "{p if p in (".gitmodules", "gradle.properties") else p + "/**"}"\n' for p in cc.NATIVE_CACHE_TREE_PATHS
)
r_cache_ok = make_verify_repo(
    "cache-paths-ok",
    {".github/workflows/native-cache.yml": "on:\n  push:\n    branches: [main]\n    paths:\n" + good_cache_paths},
    clean_ci,
)
r_cache_bad = make_verify_repo(
    "cache-paths-bad",
    {".github/workflows/native-cache.yml": "on:\n  push:\n    paths:\n      - \"kggml-runtime/native/**\"\n"},
    clean_ci,
)
verify_ok = subprocess.run([sys.executable, str(classifier), "--verify-repo", "--repo", str(r_cache_ok)], capture_output=True)
verify_bad = subprocess.run([sys.executable, str(classifier), "--verify-repo", "--repo", str(r_cache_bad)], capture_output=True, text=True)
if verify_ok.returncode == 0 and verify_bad.returncode != 0 and "NATIVE_CACHE_TREE_PATHS" in verify_bad.stderr:
    ok("--verify-repo checks native-cache.yml on.push.paths against NATIVE_CACHE_TREE_PATHS")
else:
    ko("--verify-repo native-cache.yml paths", f"ok={verify_ok.returncode} {verify_ok.stderr!r} bad={verify_bad.returncode}")

r_project = make_verify_repo(
    "unmapped-project", {"settings.gradle.kts": 'include(":kggml-core-api", ":kggml-new-engine")\n'}, clean_ci
)
verify_project = subprocess.run(
    [sys.executable, str(classifier), "--verify-repo", "--repo", str(r_project)], capture_output=True, text=True
)
if verify_project.returncode != 0 and "kggml-new-engine" in verify_project.stderr:
    ok("--verify-repo rejects a kggml-* project missing from APPLE_PROJECT_DEPENDENTS")
else:
    ko("--verify-repo rejects an unmapped project", verify_project.stderr)

print(f"\nclassify-changes tests: {passed} passed, {failed} failed")
sys.exit(0 if failed == 0 else 1)
PY
