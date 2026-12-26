#!/usr/bin/env python3
"""Regex-based change classifier for Kggml GitHub Actions workflows.

Maps every changed file in a pull request (by file extension, path regex, git change status, and binary
detection) to the exact CI platforms (`ci.yml`) and hygiene checks (`repo-hygiene.yml`) that actually need
to run. Unknown files fail safe by enabling all CI platforms plus license/docs audits.

Shared by `.github/workflows/ci.yml`, `.github/workflows/repo-hygiene.yml`, and
`scripts/tests/test-classify-changes.sh` (`./scripts/ci-local.sh`).

Usage:
  scripts/ci/classify_changes.py --base <ref> --head <ref> [--github-output <file>] [--summary <file>] [--json]
  scripts/ci/classify_changes.py --paths <path> [<path> ...] [--json]
  scripts/ci/classify_changes.py --all [--github-output <file>] [--summary <file>] [--json]
  scripts/ci/classify_changes.py --verify-repo [--repo <dir>]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

PLATFORMS = ("linux", "macos", "windows")

CI_STEP_KEYS = (
    # The full matrix (`--all`: nightly, manual dispatch, the `ci:full` label, a release pull request): cross-compiles,
    # sample packaging and the iOS device slice, which pull requests leave to it (docs/CI_WORKFLOWS.md, "CI tiers").
    "ci_full",
    "ci_native",
    "ci_macos_jvm",
    "ci_release_dry_run",
    "ci_samples_packaging",
    "ci_samples_compile",
    "ci_vulkan_desktop",
    "ci_apple_device",
)

SCRIPT_TEST_KEYS = (
    "test_wait_pr_checks",
    "test_verify_release",
    "test_check_native_arch",
    "test_audit_pe_linkage",
    "test_check_jni_critical",
    "test_audit_history",
    "test_audit_binary_symbols",
    "test_audit_apple_single_ggml",
    "test_check_c_abi",
    "test_classify_changes",
    "test_gradle_strict",
    "test_sync_session_checkout",
    "test_native_werror",
    "test_osv_scan",
    "test_sbom",
    "test_audit_hardening",
    "test_audit_glibc_baseline",
    "test_cmake_dev_checks",
    "test_publish_snapshot",
    "test_aggregate_profiles",
    "test_api_docs",
    "test_benchmark",
    "test_samples_at_tag",
    "test_report_nightly_failure",
    "test_native_size_report",
)

ALL_OUTPUT_KEYS = (
    "ci_linux",
    "ci_macos",
    "ci_windows",
    "ci_any",
    *CI_STEP_KEYS,
    "agent_parity",
    "workflow_audit",
    "license_audit",
    "docs_audit",
    "format_audit",
    "shell_lint",
    "python_lint",
    "script_tests",
    *SCRIPT_TEST_KEYS,
)

STRING_OUTPUT_KEYS = (
    "native_cache_key",
    # Which Gradle projects' Apple (Kotlin/Native) tests and native libraries a pull request needs: "all", a
    # space-separated list, or "" for none (scoped_modules below; docs/CI_WORKFLOWS.md, "Module scoping").
    "apple_test_modules",
    "macos_test_modules",
    "native_modules",
)

NATIVE_CACHE_TREE_PATHS = (
    ".gitmodules",
    "gradle.properties",
    "kggml-runtime/native",
    "kggml-whisper/native",
    "kggml-llama/native",
    "kggml-diffusion/native",
    "kggml-upscaler/native",
    "kggml-transcribe/native",
)


@dataclasses.dataclass(frozen=True)
class ChangedFile:
    """A single file entry from a git diff or synthetic test input."""

    path: str
    status: str = "M"  # A, M, D, T, ...
    is_binary: bool = False
    # ci.yml only: the diff touches nothing but trigger settings that never change what a pull request's jobs do
    # (on.pull_request.paths, on.schedule, on.workflow_dispatch, comments inside on:; set by git_changed_files).
    trigger_only: bool = False


@dataclasses.dataclass(frozen=True)
class CiRule:
    """First-match classification rule mapping a path regex to its category and CI platforms."""

    category: str
    pattern: re.Pattern[str]
    platforms: frozenset[str]
    description: str


# --------------------------------------------------------------------------------------------------------------
# Layer 1: Primary content classification (ordered most-specific -> most-general; first match wins)
# --------------------------------------------------------------------------------------------------------------

CI_RULES: tuple[CiRule, ...] = (
    CiRule(
        category="api-reference-docs",
        pattern=re.compile(r"^(?:kggml-[^/]+/Module\.md|docs/api/.*)$"),
        platforms=frozenset({"linux"}),
        description="Dokka overview pages of the API reference (built by the Ubuntu release dry-run, issue #153)",
    ),
    CiRule(
        category="docs-markdown",
        pattern=re.compile(r"(?i)\.md$"),
        platforms=frozenset(),
        description="Markdown documentation (checked by docs-audit, not compiled by ci.yml)",
    ),
    CiRule(
        category="benchmark-tooling-and-data",
        pattern=re.compile(r"^(?:scripts/bench/.*|\.sauce/.*|kggml-benchmark/results/.*|kggml-runtime/profiles/.*)$"),
        platforms=frozenset(),
        description=(
            "Device benchmark tooling (scripts/bench, Sauce Labs configs) and data (results, device-profiles.json): "
            "run by device-benchmarks.yml and checked by script-tests (test-aggregate-profiles.sh), not by ci.yml"
        ),
    ),
    CiRule(
        category="benchmark-manifest",
        pattern=re.compile(r"^benchmarks/models\.json$"),
        platforms=frozenset(),
        description=(
            "Benchmark model manifest (issue #288): read by scripts/ci/benchmark.py and benchmarks.yml, checked by "
            "license-audit and script-tests (test-benchmark.sh), not by ci.yml"
        ),
    ),
    CiRule(
        category="benchmarks-module",
        pattern=re.compile(r"^benchmarks/"),
        platforms=frozenset({"linux"}),
        description=(
            "The unpublished :benchmarks harness (Kotlin and Gradle; JVM + Android, no Apple targets): the Linux "
            "job's `check` compiles it and runs its jvmTest"
        ),
    ),
    CiRule(
        category="docs-tree",
        pattern=re.compile(r"^docs/"),
        platforms=frozenset(),
        description="Engineering documentation tree under docs/",
    ),
    CiRule(
        category="agent-harness-config",
        pattern=re.compile(r"^\.(?:agents|antigravity|claude|codex|gemini)/"),
        platforms=frozenset(),
        description="AI agent and multi-harness instructions/configs",
    ),
    CiRule(
        category="license-notice",
        pattern=re.compile(r"^(?:LICENSE|NOTICE)$"),
        platforms=frozenset(),
        description="License and upstream attribution files (verified by license-audit/docs-audit)",
    ),
    CiRule(
        category="repo-metadata-config",
        pattern=re.compile(
            r"^(?:\.gitignore|\.git-blame-ignore-revs|\.coderabbit\.yaml|\.gitleaks\.toml|\.githooks/.*|\.clang-format|\.gersemirc|\.shellcheckrc|ruff\.toml|mypy\.ini|"
            r"\.github/(?:ISSUE_TEMPLATE/.*|dependabot\.ya?ml|labeler\.ya?ml|CODEOWNERS|FUNDING\.ya?ml|"
            r"actionlint\.ya?ml|zizmor\.ya?ml))$"
        ),
        platforms=frozenset(),
        description=(
            "Repository metadata, git hooks, templates, Dependabot, Labeler, CodeRabbit, Gitleaks, clang-format, "
            "gersemi, ShellCheck, Ruff, mypy"
        ),
    ),
    CiRule(
        category="kotlin-lint-config",
        pattern=re.compile(
            r"^(?:\.editorconfig|config/detekt/.*|kggml-[^/]+/detekt-baseline\.xml|scripts/ci/lint\.sh)$"
        ),
        platforms=frozenset({"linux"}),
        description="Kotlin lint rules, Detekt config/baselines and the lint script (enforced by the Ubuntu job only)",
    ),
    CiRule(
        category="workflow-ci",
        pattern=re.compile(r"^\.github/(?:workflows/ci\.yml|actions/.*)$"),
        platforms=frozenset(PLATFORMS),
        description="Main cross-platform CI workflow itself and the composite actions it uses",
    ),
    CiRule(
        category="workflow-non-ci",
        pattern=re.compile(r"^\.github/workflows/.*\.ya?ml$"),
        platforms=frozenset(),
        description=(
            "Non-ci.yml GitHub Actions workflows (repo-hygiene, release, snapshot, desktop-natives, label, stale, ...)"
        ),
    ),
    CiRule(
        category="scripts-test-sample-sdk",
        pattern=re.compile(r"^scripts/tests/test-sample-sdk\.sh$"),
        platforms=frozenset({"linux"}),
        description="Test of the samples' kggml.sdk setting, run by the Ubuntu job's sample packaging steps only",
    ),
    CiRule(
        category="scripts-test-failed-tests",
        pattern=re.compile(r"^scripts/tests/test-failed-tests-not-cached\.sh$"),
        platforms=frozenset({"linux"}),
        description="Test that Gradle never caches a failed test run, run by the Ubuntu job after `./gradlew check`",
    ),
    CiRule(
        category="scripts-hygiene-and-local",
        pattern=re.compile(
            r"^(?:scripts/tests/.*|"
            r"scripts/(?:ci-local|install-git-hooks|sync-agent-mirrors|verify-agent-parity|issue-status|issue-milestone)\.sh|"
            r"scripts/ci/(?:audit-minimal-sample\.sh|verify-docs\.sh|verify_docs\.py|verify-licenses\.sh|verify-hosted-runners\.sh|"
            r"audit-history\.sh|wait-pr-checks\.sh|auto-approve-pr\.sh|run-android-instrumented\.sh|check-clang-format\.sh|lint-shell\.sh|"
            r"requirements-shell-lint\.txt|setup/shell-lint-venv\.sh|lint-workflows\.sh|"
            r"requirements-workflow-lint\.txt|setup/workflow-lint-venv\.sh|lint-python\.sh|"
            r"requirements-python-lint\.txt|setup/python-lint-venv\.sh|check-cmake-format\.sh|"
            r"requirements-cmake-format\.txt|setup/cmake-format-venv\.sh|osv-scan\.sh|osv_scan\.py|"
            r"upload-central-bundle\.sh|publish-snapshot\.sh|release_versions\.py|release_notes\.py|drift_audit\.py|requirements-drift-audit\.txt|pr_workflows\.py|sast_coverage\.py|"
            r"api-docs\.sh|dokka-versioning\.init\.gradle|benchmark\.py|samples-at-tag\.sh|report-nightly-failure\.sh|codeql-kotlin-diagnose\.sh|"
            r"build-native-cache\.sh))$"
        ),
        platforms=frozenset(),
        description="Repo-hygiene, local-dev, one-off audit, release-upload, and script-test shell/Python scripts",
    ),
    CiRule(
        category="scripts-ci-classifier",
        pattern=re.compile(r"^scripts/ci/classify_changes\.py$"),
        platforms=frozenset({"linux"}),
        description="Change classifier script (smoke-tested in ci.yml Linux + full unit suite in repo-hygiene)",
    ),
    CiRule(
        category="scripts-ci-linux-only",
        pattern=re.compile(
            r"^(?:scripts/ci/setup/linux\.sh|"
            r"\.clang-tidy|"
            r"scripts/ci/(?:clang-tidy|check-jni-critical)\.sh|"
            r"scripts/ci/coverage(?:\.sh|-floor\.env)|"
            r"scripts/ci/native-(?:sanitizers|coverage)\.sh|scripts/ci/sanitizers/[^/]+|"
            r"scripts/ci/audit-android-linkage\.sh|"
            r"scripts/ci/build-android-natives\.sh|"
            r"scripts/ci/(?:native-size-report\.sh|native_size_report\.py|native-size-budget\.txt)|"
            r"scripts/ci/android-lint\.sh|"
            r"scripts/ci/check-c-abi\.sh|"
            r"scripts/ci/verify-(?:whisper|llama|diffusion)-pin\.sh|"
            r"scripts/ci/(?:build-linux-baseline|audit-glibc-baseline)\.sh|scripts/ci/linux-baseline/[^/]+|"
            r"kggml-[^/]+/native/scripts/build-android\.sh)$"
        ),
        platforms=frozenset({"linux"}),
        description=(
            "Linux/Android-only CI setup, audit, pin, C ABI snapshot, clang-tidy / JNI critical checks, Kover "
            "coverage, sanitizer, and native build scripts (incl. the glibc-baseline container build of the desktop "
            "natives)"
        ),
    ),
    CiRule(
        category="scripts-ci-macos-only",
        pattern=re.compile(
            r"^(?:scripts/ci/setup/macos\.sh|"
            r"scripts/ci/check-kotlin-abi\.sh|"
            r"scripts/ios/.*\.sh|"
            r"scripts/ci/audit-apple-single-ggml\.sh|"
            r"kggml-runtime/native/scripts/apple-static-lib\.sh|"
            r"kggml-runtime/native/cmake/kggml-prelink-apple\.sh|"
            r"kggml-[^/]+/native/scripts/build-apple-static\.sh)$"
        ),
        platforms=frozenset({"macos"}),
        description="macOS/iOS-only CI setup, full Kotlin ABI (klib) check, Apple static-lib and Xcode build scripts",
    ),
    CiRule(
        category="scripts-ci-windows-only",
        pattern=re.compile(
            r"^(?:scripts/ci/setup/windows\.ps1|"
            r"kggml-runtime/native/scripts/build-windows-arm64\.cmd|"
            r"gradlew\.bat|"
            r".*\.(?:ps1|cmd|bat))$"
        ),
        platforms=frozenset({"windows"}),
        description="Windows-only setup, batch/PowerShell, and ARM64 build scripts",
    ),
    CiRule(
        category="scripts-ci-linux-macos",
        pattern=re.compile(
            r"^(?:scripts/ci/verify-ggml-pin\.sh|"
            r"scripts/ci/audit-(?:host|whisper|llama|diffusion|upscaler|transcribe)-linkage\.sh|scripts/ci/check_vocab_placement\.py|"
            r"scripts/ci/verify-transcribe-pin\.sh|"
            r"scripts/ci/audit-hardening\.sh|"
            r"scripts/ci/test-cpu-static-variants\.sh|"
            r"scripts/ci/stage-release\.sh|"
            r"scripts/ci/verify-api-docs\.sh|"
            r"scripts/ci/verify_release\.py|"
            r"scripts/ci/sbom\.py|"
            r"kggml-(?!runtime-vulkan/)[^/]+/native/scripts/build-host\.sh)$"
        ),
        platforms=frozenset({"linux", "macos"}),
        description=(
            "Linux + macOS CI scripts (host builds, linkage audits, CPU static variants, ggml pin, release dry-run)"
        ),
    ),
    CiRule(
        category="scripts-ci-linux-windows",
        pattern=re.compile(
            r"^(?:scripts/ci/(?:check_native_arch|audit_pe_linkage)\.py|scripts/ci/python\.sh|"
            r"scripts/ci/audit-gpu-addon\.sh|kggml-runtime-vulkan/native/scripts/build-host\.sh)$"
        ),
        platforms=frozenset({"linux", "windows"}),
        description="Linux + Windows cross-arch / Python helpers, GPU add-on audit, desktop Vulkan add-on staging",
    ),
    CiRule(
        category="scripts-ci-all-platforms",
        pattern=re.compile(r"^scripts/ci/.*$"),
        platforms=frozenset(PLATFORMS),
        description="Fail-safe for cross-platform CI scripts under scripts/ci/",
    ),
    CiRule(
        category="scripts-gradle-mirror",
        pattern=re.compile(r"^scripts/(?:gradle/|install-gradle-mirror\.sh$)"),
        platforms=frozenset(PLATFORMS),
        description=(
            "Maven Central mirror Gradle init scripts and their installer, used by every CI Gradle build "
            "(scripts/ci/setup/*) and by cloud agent sessions"
        ),
    ),
    CiRule(
        category="scripts-dev-other",
        pattern=re.compile(r"^scripts/[^/]+\.sh$"),
        platforms=frozenset(),
        description="Top-level developer/workflow helper scripts not invoked by ci.yml",
    ),
    CiRule(
        category="benchmark-harness-sources",
        pattern=re.compile(r"^kggml-benchmark(?:-app)?/src/(?!(?:ios|apple|macos|native)[A-Za-z0-9]*(?:Main|Test)/)"),
        platforms=frozenset({"linux"}),
        description=(
            "The unpublished on-device benchmark harness (:kggml-benchmark, :kggml-benchmark-app) outside its Apple "
            "source sets: nothing published depends on it and its tests run only with -Pkggml.benchmark=true, so the "
            "Linux job's `check` compiling it is enough on a pull request (the full matrix compiles every target)"
        ),
    ),
    CiRule(
        category="apple-ios-sources",
        pattern=re.compile(r"^(?:.+/)?src/(?:ios|apple|macos)[A-Za-z0-9]*(?:Main|Test)/"),
        platforms=frozenset({"macos"}),
        description="Apple (iOS / macOS) Kotlin Multiplatform sources and tests",
    ),
    CiRule(
        category="apple-cinterop-and-xcode",
        pattern=re.compile(
            r"(?:\.(?:def|swift|pbxproj|plist|xcscheme|xcworkspacedata|xib|storyboard|entitlements|metal|m|mm)$|"
            r"^(?:samples/[^/]+|kggml-benchmark)/iosApp/)"
        ),
        platforms=frozenset({"macos"}),
        description="Kotlin/Native cinterop .def, Swift, Objective-C, Metal, and Xcode host app files",
    ),
    CiRule(
        category="android-sources-and-config",
        pattern=re.compile(
            r"(?:^(?:.+/)?src/android(?:Main|UnitTest|HostTest|SharedTest|InstrumentedTest|DeviceTest)/|"
            r"^samples/[^/]+/androidApp/|"
            r"(?:^|/)AndroidManifest\.xml$|"
            r"(?:^|/)consumer-rules\.pro$|"
            r"(?:^|/)robolectric\.properties$)"
        ),
        platforms=frozenset({"linux"}),
        description=(
            "Android-only Kotlin sources, tests, sample androidApp modules, manifests, ProGuard rules, and Robolectric "
            "config"
        ),
    ),
    CiRule(
        category="linux-android-native-only",
        pattern=re.compile(
            r"(?:^kggml-runtime-opencl/native/|"
            r"^kggml-runtime/native/cmake/toolchains/aarch64-linux-gnu\.cmake$|"
            r"^kggml-[^/]+/native/jni/.*\.map$)"
        ),
        platforms=frozenset({"linux"}),
        description="Android/Linux OpenCL native builds, Linux ARM64 toolchain, ELF JNI version scripts",
    ),
    CiRule(
        category="vulkan-addon-native",
        pattern=re.compile(r"^kggml-runtime-vulkan/native/"),
        platforms=frozenset({"linux", "windows"}),
        description=(
            "Vulkan GPU add-on native build (Android + desktop Linux on Ubuntu, desktop Windows x64 on Windows)"
        ),
    ),
    CiRule(
        category="windows-native-toolchain",
        pattern=re.compile(r"^kggml-runtime/native/cmake/toolchains/arm64-windows-llvm\.cmake$"),
        platforms=frozenset({"windows"}),
        description="Windows ARM64 LLVM cross-compile toolchain",
    ),
    CiRule(
        category="docs-snippets-sources",
        pattern=re.compile(r"^docs-snippets/src/"),
        platforms=frozenset({"linux"}),
        description="README snippet Kotlin sources (compiled by :docs-snippets in Linux ./gradlew check)",
    ),
    CiRule(
        category="kotlin-abi-dumps",
        pattern=re.compile(r"^kggml-[^/]+/api/"),
        platforms=frozenset({"linux", "macos"}),
        description="Committed Kotlin ABI reference dumps (checkKotlinAbi: Linux `check` + macOS klib check)",
    ),
    CiRule(
        category="gradle-build-system",
        pattern=re.compile(
            r"(?:\.(?:kts|gradle|groovy|properties|xml|toml)$|(?:^|/)gradle/|^build-logic/|(?:^|/)gradlew$)"
        ),
        platforms=frozenset(PLATFORMS),
        description=(
            "Gradle build scripts, convention plugins (incl. build-logic/*.kt), version catalogs, wrappers, and "
            "properties"
        ),
    ),
    CiRule(
        category="architecture-tests",
        pattern=re.compile(r"^architecture-tests/src/"),
        platforms=frozenset({"linux"}),
        description="Konsist architecture tests (source-only rules; the Linux job's `check` runs them)",
    ),
    CiRule(
        category="kotlin-jvm-jni-desktop",
        pattern=re.compile(
            r"(?:^(?:.+/)?src/(?:jvm|jvmCommon|jni|desktop)(?:Main|Test)/|"
            r"^integration-tests/src/|"
            r"\.java$)"
        ),
        platforms=frozenset(PLATFORMS),
        description="JVM, JNI, Desktop, Java, and cross-engine integration-test sources (all 3 desktop OSes)",
    ),
    CiRule(
        category="kotlin-common",
        pattern=re.compile(r"(?:^(?:.+/)?src/common(?:Main|Test)/|\.kt$)"),
        platforms=frozenset({"linux", "macos"}),
        description=(
            "Shared KMP commonMain/commonTest Kotlin sources (Linux JVM/Android + macOS K/N & iOS; Windows deferred to "
            "nightly)"
        ),
    ),
    CiRule(
        category="native-cpp-cmake-submodules",
        pattern=re.compile(
            r"(?:\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx|inl|cl|comp|glsl|s|S|asm|cmake)$|"
            r"\.cmake\.in$|"
            r"(?:^|/)CMakeLists\.txt$|"
            r"(?:^|/)CMakePresets\.json$|"
            r"^\.gitmodules$|"
            r"^kggml-[^/]+/native/)"
        ),
        platforms=frozenset(PLATFORMS),
        description="Cross-platform native C/C++/asm sources, headers, CMake, presets, and core submodules",
    ),
)

# --------------------------------------------------------------------------------------------------------------
# Layer 1b: Step-level CI flags (applied only to files that trigger at least one CI platform)
# --------------------------------------------------------------------------------------------------------------

# Files that require rebuilding native C/C++ libraries, CTest, cross-compiles, and the Apple static libraries.
RE_CI_NATIVE_EXTRA = re.compile(
    r"(?:\.(?:metal|m|mm)$|"
    r"^scripts/ci/setup/(?:linux\.sh|macos\.sh|windows\.ps1)$|"
    r"^scripts/ci/verify-(?:ggml|whisper|llama|diffusion|transcribe)-pin\.sh$|"
    r"^scripts/ci/audit-(?:host|android|whisper|llama|diffusion|upscaler|transcribe)-linkage\.sh$|"
    r"^scripts/ci/check_vocab_placement\.py$|"
    r"^scripts/ci/build-android-natives\.sh$|"
    r"^scripts/ci/(?:native-size-report\.sh|native_size_report\.py|native-size-budget\.txt)$|"
    r"^scripts/ci/audit-gpu-addon\.sh$|"
    r"^scripts/ci/audit-apple-single-ggml\.sh$|"
    r"^scripts/ci/check-c-abi\.sh$|"
    r"^scripts/ci/test-cpu-static-variants\.sh$|"
    r"^scripts/ci/cmake-dev-checks\.sh$|"
    r"^\.clang-tidy$|"
    r"^scripts/ci/(?:clang-tidy|check-jni-critical)\.sh$|"
    r"^scripts/ci/(?:check_native_arch|audit_pe_linkage)\.py$|"
    r"^scripts/ios/build-apple-static\.sh$|"
    r"^kggml-[^/]+/native/scripts/)"
)

# Release tooling: the publishing convention, BOM constraints, release staging/audit and the Dokka inputs. A pull
# request runs the release dry-run only when it changes these; any other change (Gradle, native, sources) leaves it to
# the full matrix (nightly, `ci:full`, the release pull request; docs/CI_WORKFLOWS.md, "CI tiers").
RE_CI_RELEASE_DRY_RUN = re.compile(
    r"^(?:build-logic/convention/src/main/kotlin/com/donfuldauer/kggml/buildlogic/KggmlPublishingPlugin\.kt|"
    r"kggml-bom/.*|scripts/ci/stage-release\.sh|scripts/ci/verify-api-docs\.sh|scripts/ci/verify_release\.py|"
    r"scripts/ci/sbom\.py|kggml-[^/]+/Module\.md|docs/api/.*|"
    r"scripts/ci/(?:build-linux-baseline|audit-glibc-baseline)\.sh|scripts/ci/linux-baseline/[^/]+)$"
)

# The samples and their packaging (Android APKs, desktop jar, Xcode apps). A pull request packages the samples only
# when it changes these; library changes compile them instead (ci_samples_compile), the full matrix packages them.
RE_CI_SAMPLES_PACKAGING = re.compile(
    r"(?:^samples/|"
    r"(?:^|/)(?:AndroidManifest\.xml|consumer-rules\.pro)$|"
    r"^scripts/ios/build-sample-apps\.sh$|"
    # Run by the Ubuntu job's sample packaging steps, nowhere else on a pull request.
    r"^scripts/tests/test-sample-sdk\.sh$)"
)

# Published library modules' main sources. The samples build against this checkout (an included build, kggml.sdk), so
# these changes compile both samples on Linux (ci_samples_compile: `compileAllTargets`), without packaging them (#305).
RE_LIBRARY_MAIN_SOURCES = re.compile(r"^kggml-(?!test-support/|benchmark/|benchmark-app/)[^/]+/src/[A-Za-z0-9]+Main/")


# The desktop Vulkan add-on (#92): its Linux lavapipe and Windows module steps run on a pull request only when the
# add-on itself changes.
RE_CI_VULKAN_DESKTOP = re.compile(r"^(?:kggml-runtime-vulkan/native/|scripts/ci/audit-gpu-addon\.sh$)")

# Release-only scripts in scripts-ci-linux-macos that do not need macOS host dylibs / jvmTest.
RE_RELEASE_SCRIPT_ONLY = re.compile(
    r"^scripts/ci/(?:stage-release\.sh|verify-api-docs\.sh|verify_release\.py|sbom\.py)$"
)

# --------------------------------------------------------------------------------------------------------------
# Layer 1c: Module scoping. A change inside one module needs only that module's tests and native build, plus those of
# the modules that build on it; anything outside a module (Gradle, ci.yml, scripts, an unclassified file) needs all.
# --------------------------------------------------------------------------------------------------------------

ALL_MODULES = "all"

# The direct dependents of each Gradle project with Apple (Kotlin/Native) test tasks, as kggml.kmp.engine and the
# modules' build files declare them (the engines' commonTest uses :kggml-test-support). :kggml-benchmark depends on
# most of them but is left out: it is unpublished and its tests only run with -Pkggml.benchmark=true, so a pull request
# compiles it on Linux and the full matrix on every Apple target. `--verify-repo` checks every kggml-* project is here.
APPLE_PROJECT_DEPENDENTS: dict[str, tuple[str, ...]] = {
    "kggml-core-api": ("kggml-runtime", "kggml-model-manager", "kggml-audio"),
    "kggml-runtime": (
        "kggml-runtime-vulkan",
        "kggml-runtime-opencl",
        "kggml-test-support",
        "kggml-whisper",
        "kggml-llama",
        "kggml-diffusion",
        "kggml-upscaler",
        "kggml-transcribe",
    ),
    "kggml-runtime-vulkan": (),
    "kggml-runtime-opencl": (),
    "kggml-test-support": ("kggml-whisper", "kggml-llama", "kggml-diffusion", "kggml-upscaler", "kggml-transcribe"),
    "kggml-whisper": (),
    "kggml-llama": ("kggml-llama-agent", "kggml-llama-multimodal"),
    # Its add-ons' tests depend on :kggml-llama, whose vision and reasoning tests use the add-ons (#450, #407).
    "kggml-llama-multimodal": ("kggml-llama",),
    "kggml-llama-agent": ("kggml-llama",),
    "kggml-diffusion": (
        "kggml-diffusion-tokenizer-t5",
        "kggml-diffusion-tokenizer-umt5",
        "kggml-diffusion-tokenizer-qwen",
        "kggml-diffusion-tokenizer-mistral",
    ),
    "kggml-diffusion-tokenizer-t5": (),
    "kggml-diffusion-tokenizer-umt5": (),
    "kggml-diffusion-tokenizer-qwen": (),
    "kggml-diffusion-tokenizer-mistral": (),
    "kggml-upscaler": (),
    "kggml-transcribe": ("kggml-transcribe-fastconformer",),
    "kggml-transcribe-fastconformer": (),
    "kggml-model-manager": (),
    "kggml-audio": (),
    "kggml-benchmark": (),
}

# Projects that are not Kotlin Multiplatform modules with Apple targets (checked by --verify-repo).
NON_APPLE_PROJECTS = frozenset({"kggml-bom", "kggml-benchmark-app"})

# The native libraries each project's native/ tree builds (Android NDK step, scripts/ci/build-android-natives.sh).
# A runtime change rebuilds every library: they all link its ggml.
NATIVE_MODULE_OF_PROJECT: dict[str, str] = {
    "kggml-whisper": "whisper",
    "kggml-llama": "llama",
    "kggml-diffusion": "diffusion",
    "kggml-upscaler": "upscaler",
    "kggml-transcribe": "transcribe",
    "kggml-runtime-vulkan": "vulkan",
    "kggml-runtime-opencl": "opencl",
}

# Projects whose native build also compiles another project's native/ tree: :kggml-upscaler builds the ESRGAN subset of
# :kggml-diffusion's stable-diffusion.cpp submodule with its patch and shim scripts (#292), so a change under
# kggml-diffusion/native/ also needs the upscaler's native libraries and Apple tests.
NATIVE_TREE_SHARED_WITH: dict[str, tuple[str, ...]] = {
    "kggml-diffusion": ("kggml-upscaler",),
}

RE_PROJECT_PATH = re.compile(r"^(kggml-[a-z0-9-]+)/")
# Files of a project that reach its Kotlin/Native (Apple) compilations: shared and Apple source sets, cinterop
# definitions, the klib ABI dump, and the native code the Apple static libraries are built from.
RE_APPLE_RELEVANT = re.compile(
    r"^kggml-[a-z0-9-]+/(?:src/(?:common|apple|ios|macos|native)[A-Za-z0-9]*(?:Main|Test)/|src/nativeInterop/|"
    r"api/[^/]+\.klib\.api$|native/)"
)
# The subset that also needs the macOS (macosArm64) tests on a pull request: macOS-specific source sets and native
# code. Shared Kotlin (commonMain/commonTest, ios*) runs the same on the iOS simulator; the full matrix runs both.
RE_MACOS_RELEVANT = re.compile(
    r"^kggml-[a-z0-9-]+/(?:src/(?:apple|macos|native)[A-Za-z0-9]*(?:Main|Test)/|src/nativeInterop/|native/)"
)
# Files of a project that reach no Kotlin/Native compilation (JVM, JNI, desktop and Android source sets, the JVM and
# Android ABI dumps): the macOS job runs only its JVM tests for them.
RE_APPLE_IRRELEVANT = re.compile(
    r"^kggml-[a-z0-9-]+/(?:src/(?:jvm|jni|desktop|android)[A-Za-z0-9]*(?:Main|Test)/|api/(?:jvm|android)/)"
)


def apple_dependents_closure(project: str) -> set[str]:
    """`project` and every project whose Apple tests compile against it (APPLE_PROJECT_DEPENDENTS, transitively)."""
    seen: set[str] = set()
    pending = [project]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        pending.extend(APPLE_PROJECT_DEPENDENTS.get(current, ()))
    return seen


def file_module_scopes(path: str, native: bool) -> tuple[set[str] | None, set[str] | None, set[str] | None]:
    """(Apple test projects, macOS test projects, native modules) one file needs; None means every one.

    Called only for files that reach a CI platform. A file outside a known project, or a build file inside one, needs
    everything; a project's JVM/Android-only files need no Apple test.
    """
    match = RE_PROJECT_PATH.match(path)
    project = match.group(1) if match else None
    if project is None or project not in APPLE_PROJECT_DEPENDENTS:
        apple: set[str] | None = None
        macos: set[str] | None = None
    elif RE_APPLE_RELEVANT.search(path):
        apple = apple_dependents_closure(project)
        if path.startswith(f"{project}/native/"):
            for sharer in NATIVE_TREE_SHARED_WITH.get(project, ()):
                apple |= apple_dependents_closure(sharer)
        macos = apple if RE_MACOS_RELEVANT.search(path) else set()
    elif RE_APPLE_IRRELEVANT.search(path):
        apple, macos = set(), set()
    else:
        apple = macos = None
    if not native:
        native_scope: set[str] | None = set()
    elif project is not None and path.startswith(f"{project}/native/") and project in NATIVE_MODULE_OF_PROJECT:
        native_scope = {NATIVE_MODULE_OF_PROJECT[project]}
        native_scope |= {NATIVE_MODULE_OF_PROJECT[sharer] for sharer in NATIVE_TREE_SHARED_WITH.get(project, ())}
    else:
        native_scope = None
    return apple, macos, native_scope


def format_scope(scope: set[str] | None, gradle_paths: bool) -> str:
    """Returns "all" for None, else the sorted names (as Gradle project paths when `gradle_paths`), space-separated."""
    if scope is None:
        return ALL_MODULES
    return " ".join(sorted(f":{name}" if gradle_paths else name for name in scope))


# --------------------------------------------------------------------------------------------------------------
# Layer 2: Repo-hygiene audit rules (additive: a file may require multiple hygiene checks)
# --------------------------------------------------------------------------------------------------------------

RE_CI_WORKFLOW = re.compile(r"^\.github/workflows/ci\.yml$")
RE_REPO_HYGIENE_WF = re.compile(r"^\.github/workflows/repo-hygiene\.yml$")

RE_AGENT_PARITY = re.compile(
    r"^(?:(?:AGENTS|CLAUDE|GEMINI)\.md|"
    r"\.(?:agents|antigravity|claude|codex|gemini)/.*|"
    r"scripts/(?:verify-agent-parity|sync-agent-mirrors)\.sh|"
    r"scripts/ci/python\.sh)$"
)

# Workflows and Dependabot configuration, the hosted-runner audit, the actionlint + zizmor gate
# (scripts/ci/lint-workflows.sh, #204) with its configuration, pins and the ShellCheck it runs on `run:` blocks, and the
# SAST coverage audit (scripts/ci/sast_coverage.py, #265; it reads the workflows with pr_workflows.py's parser).
RE_WORKFLOW_AUDIT = re.compile(
    r"^(?:\.github/(?:workflows|actions)/.*\.ya?ml|"
    r"\.github/(?:actionlint|zizmor|dependabot)\.ya?ml|"
    r"\.shellcheckrc|"
    r"scripts/ci/(?:verify-hosted-runners|lint-workflows|lint-shell)\.sh|"
    r"scripts/ci/requirements-(?:workflow|shell)-lint\.txt|"
    r"scripts/ci/setup/(?:workflow-lint-venv|linux)\.sh|"
    r"scripts/tests/test-(?:verify-hosted-runners|lint-workflows)\.sh|"
    r"scripts/ci/(?:sast_coverage|pr_workflows)\.py|scripts/tests/test_sast_coverage\.py)$"
)

# Matches the data/binary extension list audited by scripts/ci/verify-licenses.sh.
RE_DATA_BINARY_EXT = re.compile(
    r"(?i)\.(?:bin|gguf|ggml|safetensors|ckpt|pt|pth|onnx|tflite|mlmodel|mlpackage|"
    r"npy|npz|wav|pcm|raw|f32|mp3|flac|ogg|m4a|png|jpe?g|gif|webp|bmp|ico|icns|"
    r"zip|jar|aar|tar|gz|tgz|xz|7z)$"
)

RE_LICENSE_AUDIT = re.compile(
    r"(?:^(?:LICENSE|NOTICE|\.gitmodules)$|"
    r"^kggml-[^/]+/native/third_party/|"
    r"(?:^|/)CMakeLists\.txt$|"
    r"\.cmake$|"
    r"^scripts/ci/verify-licenses\.sh$|"
    r"^scripts/tests/test-verify-licenses\.sh$|"
    r"^benchmarks/models\.json$)"
)

RE_DOCS_AUDIT = re.compile(
    r"(?:(?i:\.md$)|"
    r"^(?:NOTICE|kggml-bom/build\.gradle\.kts|gradle\.properties|gradle/libs\.versions\.toml)$|"
    r"^docs-snippets/|"
    r"^kggml-[a-z0-9-]+/src/[A-Za-z0-9]*Main/.*\.kt$|"
    r"^scripts/ci/verify[-_]docs\.(?:sh|py)$|"
    r"^scripts/tests/test-verify-docs\.sh$)"
)

# First-party C/C++/Objective-C++ sources and the clang-format style/check (scripts/ci/check-clang-format.sh, #142),
# plus first-party CMake files and the gersemi style/check (scripts/ci/check-cmake-format.sh, #204).
RE_FORMAT_AUDIT = re.compile(
    r"(?:^kggml-[^/]+/native/(?:src|jni|include|tests|shared)/(?:.*/)?[^/]+\.(?:c|cc|cpp|h|hpp|m|mm)$|"
    r"^(?!(?:.*/)?third_party/)(?:.*/)?(?:CMakeLists\.txt|[^/]+\.cmake|[^/]+\.cmake\.in)$|"
    r"^\.(?:clang-format|gersemirc)$|"
    r"^scripts/ci/check-(?:clang|cmake)-format\.sh$|"
    r"^scripts/ci/requirements-cmake-format\.txt$|"
    r"^scripts/ci/setup/(?:linux|macos|cmake-format-venv)\.sh$|"
    r"^scripts/tests/test-check-(?:clang|cmake)-format\.sh$)"
)

# First-party shell scripts (every tracked *.sh outside third_party/ and the git hooks) and the ShellCheck/shfmt gate
# (scripts/ci/lint-shell.sh, #204).
RE_SHELL_LINT = re.compile(
    r"(?:^(?!(?:.*/)?third_party/).*\.sh$|"
    r"^\.githooks/|"
    r"^\.shellcheckrc$|"
    r"^scripts/ci/requirements-shell-lint\.txt$)"
)

# First-party Python scripts (every tracked *.py outside third_party/) and the Ruff + mypy gate
# (scripts/ci/lint-python.sh, #204) with its configuration and pins.
RE_PYTHON_LINT = re.compile(
    r"(?:^(?!(?:.*/)?third_party/).*\.py$|"
    r"^(?:ruff\.toml|mypy\.ini)$|"
    r"^scripts/ci/(?:lint-python\.sh|requirements-python-lint\.txt|setup/python-lint-venv\.sh)$|"
    r"^scripts/tests/test-lint-python\.sh$)"
)

SCRIPT_TEST_PATTERNS: dict[str, re.Pattern[str]] = {
    # pr_workflows.py imports classify_changes.py's glob matcher, and its test reads every workflow of the repository.
    # test-wait-pr-checks.sh also runs the unit tests of drift_audit.py's CodeRabbit approval and merge flow and
    # test-issue-milestone.sh and test-auto-approve-pr.sh.
    "test_wait_pr_checks": re.compile(
        r"^(?:scripts/(?:ci/wait-pr-checks\.sh|tests/test-wait-pr-checks\.sh|ci/pr_workflows\.py|"
        r"ci/auto-approve-pr\.sh|tests/test-auto-approve-pr\.sh|"
        r"tests/test_pr_workflows\.py|ci/drift_audit\.py|tests/test_drift_audit\.py|ci/classify_changes\.py|"
        r"issue-milestone\.sh|tests/test-issue-milestone\.sh)|"
        r"\.github/workflows/[^/]+\.ya?ml)$"
    ),
    "test_verify_release": re.compile(
        r"^scripts/(?:ci/verify_release\.py|ci/python\.sh|tests/test-verify-release\.sh|"
        r"ci/release_versions\.py|ci/verify_docs\.py|tests/test-release-versions\.sh|"
        r"ci/release_notes\.py|ci/release-notes-template\.md|tests/test-release-notes\.sh|"
        r"ci/upload-central-bundle\.sh|tests/test_upload_central_bundle\.py)$"
    ),
    "test_check_native_arch": re.compile(
        r"^scripts/(?:ci/check_native_arch\.py|ci/python\.sh|tests/test-check-native-arch\.sh)$"
    ),
    "test_audit_pe_linkage": re.compile(
        r"^scripts/(?:ci/audit_pe_linkage\.py|ci/python\.sh|tests/test-audit-pe-linkage\.sh)$"
    ),
    "test_check_jni_critical": re.compile(r"^scripts/(?:ci/check-jni-critical|tests/test-check-jni-critical)\.sh$"),
    "test_audit_history": re.compile(r"^scripts/(?:ci/audit-history|tests/test-audit-history)\.sh$"),
    "test_audit_binary_symbols": re.compile(r"^scripts/(?:audit-binary-symbols|tests/test-audit-binary-symbols)\.sh$"),
    "test_audit_apple_single_ggml": re.compile(
        r"^scripts/(?:ci/audit-apple-single-ggml|tests/test-audit-apple-single-ggml)\.sh$"
    ),
    "test_check_c_abi": re.compile(r"^scripts/(?:ci/check-c-abi|tests/test-check-c-abi)\.sh$"),
    "test_gradle_strict": re.compile(
        r"^scripts/(?:ci/gradle-strict\.sh|ci/gradle-deprecations-allowlist\.txt|tests/test-gradle-strict\.sh)$"
    ),
    "test_sync_session_checkout": re.compile(
        r"^scripts/(?:sync-session-checkout|tests/test-sync-session-checkout)\.sh$"
    ),
    "test_sbom": re.compile(r"^scripts/(?:ci/sbom\.py|ci/python\.sh|tests/test-sbom\.sh)$"),
    "test_audit_hardening": re.compile(r"^scripts/(?:ci/audit-hardening\.sh|tests/test-audit-hardening\.sh)$"),
    "test_audit_glibc_baseline": re.compile(
        r"^scripts/(?:ci/audit-glibc-baseline\.sh|tests/test-audit-glibc-baseline\.sh)$"
    ),
    # Its test also checks snapshot.yml's publish job and post-release.yml's retire-snapshot job.
    "test_publish_snapshot": re.compile(
        r"^(?:scripts/(?:ci/publish-snapshot\.sh|tests/test-publish-snapshot\.sh)|"
        r"\.github/workflows/(?:snapshot|post-release)\.yml)$"
    ),
    # The versioned API reference of api-docs.yml (scripts/ci/api-docs.sh and its init script for older tags).
    "test_api_docs": re.compile(
        r"^(?:scripts/(?:ci/api-docs\.sh|ci/dokka-versioning\.init\.gradle|tests/test-api-docs\.sh)|"
        r"\.github/workflows/api-docs\.yml)$"
    ),
    "test_cmake_dev_checks": re.compile(r"^scripts/(?:ci/cmake-dev-checks\.sh|tests/test-cmake-dev-checks\.sh)$"),
    "test_osv_scan": re.compile(r"^scripts/(?:ci/osv-scan\.sh|ci/osv_scan\.py|ci/python\.sh|tests/test-osv-scan\.sh)$"),
    "test_aggregate_profiles": re.compile(
        r"^(?:scripts/bench/(?:aggregate_profiles|collect_results|bench_rules)\.py|scripts/tests/test-aggregate-profiles\.sh|"
        r"kggml-benchmark/results/.*|kggml-runtime/profiles/.*|"
        r"kggml-runtime/src/commonMain/kotlin/com/donfuldauer/kggml/runtime/DeviceProfileTable\.kt)$"
    ),
    "test_native_werror": re.compile(
        r"^(?:kggml-runtime/native/cmake/kggml-common\.cmake|scripts/tests/test-native-werror\.sh)$"
    ),
    # The benchmark driver (issue #288), its tests and the model manifest they validate.
    "test_benchmark": re.compile(
        r"^(?:scripts/(?:ci/benchmark\.py|tests/test-benchmark\.sh|tests/test_benchmark\.py)|benchmarks/models\.json)$"
    ),
    # The release tag's samples against Maven Central (#305; post-release.yml via samples-at-tag.yml).
    "test_samples_at_tag": re.compile(r"^scripts/(?:ci/samples-at-tag\.sh|tests/test-samples-at-tag\.sh)$"),
    # The nightly full-matrix and weekly CodeQL failure issues (ci.yml job `nightly-report`, codeql.yml job
    # `scheduled-report`, docs/CI_WORKFLOWS.md "CI tiers") and the CodeQL Kotlin build diagnosis (#357).
    "test_report_nightly_failure": re.compile(
        r"^scripts/(?:ci/report-nightly-failure\.sh|tests/test-report-nightly-failure\.sh|"
        r"ci/codeql-kotlin-diagnose\.sh|tests/test-codeql-kotlin-diagnose\.sh)$"
    ),
    # The native size report and its budgets (issue #450; scripts/ci/build-android-natives.sh runs it).
    "test_native_size_report": re.compile(
        r"^scripts/(?:ci/native-size-report\.sh|ci/native_size_report\.py|ci/native-size-budget\.txt|ci/python\.sh|"
        r"tests/test-native-size-report\.sh)$"
    ),
    "test_classify_changes": re.compile(
        r"^(?:scripts/ci/classify_changes\.py|scripts/tests/test-classify-changes\.sh|"
        r"\.github/workflows/(?:ci|repo-hygiene)\.yml)$"
    ),
}


def compute_native_cache_key(repo: Path, ref: str = "HEAD") -> str:
    """Computes a deterministic 16-char SHA-256 hash of core native sources and submodule pins at `ref`."""
    proc = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", ref, "--", *NATIVE_CACHE_TREE_PATHS],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return "none"
    # Exclude Markdown docs (e.g. native/README.md) so doc-only edits do not bust compiled native caches.
    lines = [
        line
        for line in proc.stdout.decode("utf-8", errors="surrogateescape").splitlines()
        if not line.lower().endswith(".md")
    ]
    if not lines:
        return "none"
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def classify_file(change: ChangedFile) -> tuple[str, frozenset[str]]:
    """Returns (category, ci_platforms) for a single changed file."""
    if change.trigger_only and RE_CI_WORKFLOW.search(change.path):
        # Which pull requests start ci.yml, or when it runs on main, changed, not what its jobs do on a pull request:
        # no platform job needs to run.
        return "workflow-ci-triggers", frozenset()
    for rule in CI_RULES:
        if rule.pattern.search(change.path):
            return rule.category, rule.platforms
    return "unclassified-failsafe", frozenset(PLATFORMS)


def classify_changes(
    changes: Iterable[ChangedFile],
    force_all: bool = False,
    native_cache_key: str = "none",
    local: bool = False,
) -> dict:
    """Classifies a sequence of ChangedFile objects into workflow outputs and per-file details.

    `local` (./scripts/ci-local.sh, `--local`): ci.yml runs no platform job or step. The local gate never executes
    ci.yml, only its own commands and the shared scripts, which are classified on their own; a ci.yml edit still gets
    the workflow audit and the script tests that read it (repo-hygiene routing is unchanged).
    """
    outputs: dict[str, bool] = {key: force_all for key in ALL_OUTPUT_KEYS}
    details: list[dict] = []

    if force_all:
        return {
            "outputs": outputs,
            "native_cache_key": native_cache_key,
            "apple_test_modules": ALL_MODULES,
            "macos_test_modules": ALL_MODULES,
            "native_modules": ALL_MODULES,
            "files": details,
            "forced_all": True,
        }

    # Module scopes (Layer 1c); None once any file needs every module.
    apple_scope: set[str] | None = set()
    macos_scope: set[str] | None = set()
    native_scope: set[str] | None = set()

    def merge(acc: set[str] | None, add: set[str] | None) -> set[str] | None:
        return None if acc is None or add is None else acc | add

    for change in changes:
        category, platforms = classify_file(change)
        if local and category == "workflow-ci":
            platforms = frozenset()
        triggers: list[str] = []

        for platform in PLATFORMS:
            if platform in platforms:
                outputs[f"ci_{platform}"] = True
                triggers.append(f"ci:{platform}")

        is_hygiene_wf = bool(RE_REPO_HYGIENE_WF.search(change.path))
        is_unclassified = category == "unclassified-failsafe"
        is_ci_wf = category == "workflow-ci"

        if platforms:
            file_native = (
                is_ci_wf
                or is_unclassified
                or category
                in (
                    "native-cpp-cmake-submodules",
                    "linux-android-native-only",
                    "vulkan-addon-native",
                    "windows-native-toolchain",
                )
                or bool(RE_CI_NATIVE_EXTRA.search(change.path))
            )
            file_release = is_ci_wf or is_unclassified or bool(RE_CI_RELEASE_DRY_RUN.search(change.path))
            file_samples = is_ci_wf or is_unclassified or bool(RE_CI_SAMPLES_PACKAGING.search(change.path))
            file_vulkan_desktop = is_ci_wf or is_unclassified or bool(RE_CI_VULKAN_DESKTOP.search(change.path))
            # Linux compiles the samples' desktop and Android code; an Apple-only source set has nothing there.
            file_samples_compile = "linux" in platforms and bool(RE_LIBRARY_MAIN_SOURCES.search(change.path))
            file_macos_jvm = "macos" in platforms and (
                file_native
                or category
                in (
                    "workflow-ci",
                    "unclassified-failsafe",
                    "kotlin-jvm-jni-desktop",
                    "gradle-build-system",
                    "scripts-ci-all-platforms",
                )
                or (category == "scripts-ci-linux-macos" and not RE_RELEASE_SCRIPT_ONLY.search(change.path))
            )

            file_apple, file_macos, file_native_scope = file_module_scopes(change.path, file_native)
            if is_ci_wf or is_unclassified:
                file_apple = file_macos = file_native_scope = None
            if "macos" in platforms:
                apple_scope = merge(apple_scope, file_apple)
                macos_scope = merge(macos_scope, file_macos)
            native_scope = merge(native_scope, file_native_scope)

            if file_native:
                outputs["ci_native"] = True
                triggers.append("step:native")
            if file_macos_jvm:
                outputs["ci_macos_jvm"] = True
                triggers.append("step:macos-jvm")
            if file_release:
                outputs["ci_release_dry_run"] = True
                triggers.append("step:release-dry-run")
            if file_samples:
                outputs["ci_samples_packaging"] = True
                triggers.append("step:samples-packaging")
            if file_samples_compile:
                outputs["ci_samples_compile"] = True
                triggers.append("step:samples-compile")
            if file_vulkan_desktop:
                outputs["ci_vulkan_desktop"] = True
                triggers.append("step:vulkan-desktop")

        if is_hygiene_wf or RE_AGENT_PARITY.search(change.path):
            outputs["agent_parity"] = True
            triggers.append("agent-parity")

        if is_hygiene_wf or RE_WORKFLOW_AUDIT.search(change.path):
            outputs["workflow_audit"] = True
            triggers.append("workflow-audit")

        if (
            is_hygiene_wf
            or is_unclassified
            or change.status == "D"
            or change.is_binary
            or RE_LICENSE_AUDIT.search(change.path)
            or RE_DATA_BINARY_EXT.search(change.path)
        ):
            outputs["license_audit"] = True
            triggers.append("license-audit")

        if is_hygiene_wf or is_unclassified or change.status == "D" or RE_DOCS_AUDIT.search(change.path):
            outputs["docs_audit"] = True
            triggers.append("docs-audit")

        if is_hygiene_wf or is_unclassified or RE_FORMAT_AUDIT.search(change.path):
            outputs["format_audit"] = True
            triggers.append("format-audit")

        if is_hygiene_wf or is_unclassified or RE_SHELL_LINT.search(change.path):
            outputs["shell_lint"] = True
            triggers.append("shell-lint")

        if is_hygiene_wf or is_unclassified or RE_PYTHON_LINT.search(change.path):
            outputs["python_lint"] = True
            triggers.append("python-lint")

        for test_key, pattern in SCRIPT_TEST_PATTERNS.items():
            if is_hygiene_wf or pattern.search(change.path):
                outputs[test_key] = True
                triggers.append(test_key.replace("_", "-"))

        details.append(
            {
                "path": change.path,
                "status": change.status,
                "binary": change.is_binary,
                "category": category,
                "triggers": triggers,
            }
        )

    outputs["ci_any"] = outputs["ci_linux"] or outputs["ci_macos"] or outputs["ci_windows"]
    # The iOS device slice (iosArm64) of the Apple static libraries: the steps that publish or link it need it.
    outputs["ci_apple_device"] = outputs["ci_release_dry_run"] or outputs["ci_samples_packaging"]
    outputs["script_tests"] = any(outputs[k] for k in SCRIPT_TEST_KEYS)
    if not outputs["ci_macos"]:
        apple_scope, macos_scope = set(), set()
    elif apple_scope == set() and not any(
        outputs[k] for k in ("ci_native", "ci_macos_jvm", "ci_release_dry_run", "ci_samples_packaging")
    ):
        # Nothing left for the macOS job: no Apple test, native build, macOS JVM test or packaging (a JVM ABI dump).
        outputs["ci_macos"] = False
        outputs["ci_any"] = outputs["ci_linux"] or outputs["ci_windows"]
    if not outputs["ci_native"]:
        native_scope = set()
    return {
        "outputs": outputs,
        "native_cache_key": native_cache_key,
        "apple_test_modules": format_scope(apple_scope, gradle_paths=True),
        "macos_test_modules": format_scope(macos_scope, gradle_paths=True),
        "native_modules": format_scope(native_scope, gradle_paths=False),
        "files": details,
        "forced_all": False,
    }


# --------------------------------------------------------------------------------------------------------------
# Git diff reader
# --------------------------------------------------------------------------------------------------------------


def git_changed_files(repo: Path, base: str, head: str) -> list[ChangedFile]:
    """Reads changed files, status (A/M/D), and binary flags between base...head."""
    diff_range = f"{base}...{head}"
    status_proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-status", "--no-renames", "-z", diff_range],
        check=True,
        capture_output=True,
    )
    numstat_proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "--numstat", "--no-renames", "-z", diff_range],
        check=True,
        capture_output=True,
    )

    binary_paths: set[str] = set()
    for entry in numstat_proc.stdout.split(b"\0"):
        if not entry:
            continue
        parts = entry.decode("utf-8", errors="surrogateescape").split("\t", 2)
        if len(parts) == 3 and parts[0] == "-" and parts[1] == "-":
            binary_paths.add(parts[2])

    tokens = status_proc.stdout.split(b"\0")
    changes: list[ChangedFile] = []
    i = 0
    while i + 1 < len(tokens):
        raw_status = tokens[i].decode("utf-8", errors="surrogateescape")
        if not raw_status:
            i += 1
            continue
        path = tokens[i + 1].decode("utf-8", errors="surrogateescape")
        status = raw_status[0]
        trigger_only = (
            status == "M" and bool(RE_CI_WORKFLOW.search(path)) and ci_workflow_trigger_only(repo, base, head, path)
        )
        changes.append(ChangedFile(path=path, status=status, is_binary=path in binary_paths, trigger_only=trigger_only))
        i += 2
    return changes


def git_show(repo: Path, ref: str, path: str) -> str | None:
    proc = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{path}"], capture_output=True, check=False)
    return proc.stdout.decode("utf-8", errors="surrogateescape") if proc.returncode == 0 else None


def ci_workflow_trigger_only(repo: Path, base: str, head: str, path: str) -> bool:
    """True when ci.yml differs between merge-base(base, head) and head only in trigger-only lines.

    Those are on.pull_request.paths (adding a non-CI script means excluding it there, --verify-repo), on.schedule and
    on.workflow_dispatch (when the workflow runs on main or by hand) and comments inside on: (trigger_only_lines). None
    of them changes what the jobs do on a pull request, so none must run the whole matrix. Any other difference (the
    jobs, on.pull_request.types / branches, env, ...), or a git error, returns False (the fail-safe full ci.yml
    classification).
    """
    merge_base = subprocess.run(
        ["git", "-C", str(repo), "merge-base", base, head], capture_output=True, text=True, check=False
    )
    if merge_base.returncode != 0:
        return False
    old = git_show(repo, merge_base.stdout.strip(), path)
    new = git_show(repo, head, path)
    if old is None or new is None:
        return False
    return strip_trigger_only_lines(old) == strip_trigger_only_lines(new)


def parse_path_specs(specs: Iterable[str]) -> list[ChangedFile]:
    """Parses CLI path specs: `path`, `STATUS\\tpath`, or `STATUS\\tpath\\tbinary`."""
    changes: list[ChangedFile] = []
    for raw in specs:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) == 1:
            changes.append(ChangedFile(path=parts[0]))
        elif len(parts) == 2:
            changes.append(ChangedFile(path=parts[1], status=parts[0]))
        else:
            changes.append(
                ChangedFile(path=parts[1], status=parts[0], is_binary=parts[2].lower() in ("1", "true", "binary"))
            )
    return changes


# --------------------------------------------------------------------------------------------------------------
# Repository self-audit (--verify-repo): ensures zero unclassified tracked files & 100% parity with ci.yml paths
# --------------------------------------------------------------------------------------------------------------


def gha_glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translates a GitHub Actions `paths` glob pattern to an anchored Python regex."""
    i = 0
    n = len(pattern)
    out: list[str] = ["^"]
    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    # `**/` matches zero or more directories (including repo root).
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pattern[j] in ("!", "^"):
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(ch))
                i += 1
            else:
                inner = pattern[i + 1 : j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                out.append(f"[{inner}]")
                i = j + 1
        else:
            out.append(re.escape(ch))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def matches_gha_paths(path: str, patterns: list[str]) -> bool:
    """Evaluates an ordered GitHub Actions `paths:` list (including `!` negations) against one path."""
    matched = False
    for pat in patterns:
        if pat.startswith("!"):
            if gha_glob_to_regex(pat[1:]).match(path):
                matched = False
        elif gha_glob_to_regex(pat).match(path):
            matched = True
    return matched


# on: triggers whose whole block (key line and everything nested under it) never changes what a pull request's jobs do.
TRIGGER_ONLY_ON_KEYS = frozenset({"schedule:", "workflow_dispatch:"})


def yaml_key(stripped: str) -> str:
    """A stripped YAML line without its trailing ` # comment` (keys here never contain ` #`)."""
    return stripped.split(" #", 1)[0].rstrip()


def trigger_only_lines(lines: list[str]) -> set[int]:
    """Indices of the lines of a workflow's on: block that never change what its jobs do on a pull request.

    The `on.pull_request.paths:` line and its list, the `on.schedule:` and `on.workflow_dispatch:` blocks (key line and
    every deeper-indented or blank line), and every comment line inside on:. Everything else, on.pull_request.types /
    branches included, is kept: it decides which pull requests run the jobs.
    """
    in_on = False
    in_pr = False
    block_indent: int | None = None  # set while inside a dropped block: the indent of its key line
    drop: set[int] = set()
    for i, raw in enumerate(lines):
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip(" "))
        if block_indent is not None:
            if not stripped or indent > block_indent:
                drop.add(i)
                continue
            block_indent = None
        if not stripped:
            continue
        if stripped.startswith("#"):
            if in_on and indent > 0:
                drop.add(i)
            continue
        key = yaml_key(stripped)
        if indent == 0:
            in_on = key == "on:"
            in_pr = False
            continue
        if not in_on:
            continue
        if indent == 2:
            in_pr = key == "pull_request:"
            if key in TRIGGER_ONLY_ON_KEYS:
                block_indent = indent
                drop.add(i)
            continue
        if in_pr and indent == 4 and key == "paths:":
            block_indent = indent
            drop.add(i)
    return drop


def strip_trigger_only_lines(text: str) -> str:
    """The workflow text without its trigger-only lines (trigger_only_lines); empty-string-safe for a missing block."""
    lines = text.splitlines()
    drop = trigger_only_lines(lines)
    return "\n".join(line for i, line in enumerate(lines) if i not in drop)


def extract_pull_request_paths(workflow_path: Path, event: str = "pull_request") -> list[str]:
    """Extracts the `on.<event>.paths` list (default `on.pull_request.paths`) from a workflow YAML without PyYAML."""
    lines = workflow_path.read_text(encoding="utf-8").splitlines()
    in_on = False
    in_pr = False
    in_paths = False
    paths_indent = 0
    patterns: list[str] = []

    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent == 0:
            in_on = stripped == "on:"
            in_pr = False
            in_paths = False
            continue
        if not in_on:
            continue
        if indent == 2:
            in_pr = stripped == f"{event}:"
            in_paths = False
            continue
        if not in_pr:
            continue
        if indent == 4:
            in_paths = stripped == "paths:"
            paths_indent = indent
            continue
        if in_paths:
            if indent <= paths_indent:
                in_paths = False
                continue
            m = re.match(r"^\s*-\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))\s*(?:#.*)?$", raw)
            if m:
                patterns.append(m.group(1) or m.group(2) or m.group(3))
    return patterns


def verify_repo(repo: Path) -> int:
    """Audits every tracked file in the repository and workflow wiring for consistency."""
    errors: list[str] = []

    tracked = [
        line
        for line in subprocess.run(["git", "-C", str(repo), "ls-files", "-z"], check=True, capture_output=True)
        .stdout.decode("utf-8", errors="surrogateescape")
        .split("\0")
        if line
    ]
    if not tracked:
        print("classify_changes: no tracked files found", file=sys.stderr)
        return 1

    ci_wf = repo / ".github/workflows/ci.yml"
    ci_paths = extract_pull_request_paths(ci_wf) if ci_wf.is_file() else []
    if not ci_paths:
        errors.append(f"{ci_wf}: missing on.pull_request.paths filter")

    unclassified: list[str] = []
    missing_from_ci_paths: list[str] = []
    extra_in_ci_paths: list[str] = []

    for rel in tracked:
        category, platforms = classify_file(ChangedFile(path=rel))
        if category == "unclassified-failsafe":
            unclassified.append(rel)
        needs_ci = bool(platforms)
        if ci_paths:
            matched_ci = matches_gha_paths(rel, ci_paths)
            if needs_ci and not matched_ci:
                missing_from_ci_paths.append(f"{rel} ({category} -> {sorted(platforms)})")
            elif not needs_ci and matched_ci:
                extra_in_ci_paths.append(f"{rel} ({category})")

    if unclassified:
        errors.append(f"{len(unclassified)} tracked file(s) fell into unclassified-failsafe: {unclassified[:10]}")
    if missing_from_ci_paths:
        errors.append(
            "tracked file(s) need ci.yml per classify_changes.py but are NOT matched by ci.yml on.pull_request.paths: "
            + ", ".join(missing_from_ci_paths[:10])
        )
    if extra_in_ci_paths:
        errors.append(
            "tracked file(s) do NOT need ci.yml per classify_changes.py but ARE matched by ci.yml "
            "on.pull_request.paths: " + ", ".join(extra_in_ci_paths[:10])
        )

    # The warm-up of the native caches on main (native-cache.yml) runs exactly when the native cache key can change.
    cache_wf = repo / ".github/workflows/native-cache.yml"
    if cache_wf.is_file():
        expected = sorted(
            p if p in (".gitmodules", "gradle.properties") else f"{p}/**" for p in NATIVE_CACHE_TREE_PATHS
        )
        actual = sorted(extract_pull_request_paths(cache_wf, event="push"))
        if actual != expected:
            errors.append(
                f"{cache_wf.relative_to(repo)}: on.push.paths {actual} must be NATIVE_CACHE_TREE_PATHS {expected}"
            )

    # Every kggml-* Gradle project is in the module-scoping map (Layer 1c), so its changes scope its Apple tests.
    settings = repo / "settings.gradle.kts"
    if settings.is_file():
        projects = set(re.findall(r'":(kggml-[a-z0-9-]+)"', settings.read_text(encoding="utf-8")))
        unmapped = sorted(projects - set(APPLE_PROJECT_DEPENDENTS) - NON_APPLE_PROJECTS)
        if unmapped:
            errors.append(f"settings.gradle.kts projects missing from APPLE_PROJECT_DEPENDENTS: {unmapped}")
        stale = sorted((set(APPLE_PROJECT_DEPENDENTS) | NON_APPLE_PROJECTS) - projects)
        if projects and stale:
            errors.append(f"APPLE_PROJECT_DEPENDENTS / NON_APPLE_PROJECTS name unknown projects: {stale}")

    # Verify every `needs.classify.outputs.<key>` referenced in workflows is emitted by this classifier.
    known_keys = set(ALL_OUTPUT_KEYS) | set(STRING_OUTPUT_KEYS)
    for wf_rel in (".github/workflows/ci.yml", ".github/workflows/repo-hygiene.yml"):
        wf_file = repo / wf_rel
        if not wf_file.is_file():
            continue
        text = wf_file.read_text(encoding="utf-8")
        for m in re.finditer(r"needs\.classify\.outputs\.([a-z0-9_]+)", text):
            key = m.group(1)
            if key not in known_keys:
                errors.append(f"{wf_rel}: references unknown classify output '{key}'")

    if errors:
        for msg in errors:
            print(f"classify_changes: FAIL: {msg}", file=sys.stderr)
        return 1

    print(
        f"classify_changes: OK ({len(tracked)} tracked files explicitly classified; "
        f"100% parity with {len(ci_paths)} ci.yml paths patterns)"
    )
    return 0


# --------------------------------------------------------------------------------------------------------------
# Output formatters (GitHub Actions outputs & Markdown job summary)
# --------------------------------------------------------------------------------------------------------------


def write_github_output(path: Path, report: dict) -> None:
    outputs = report["outputs"]
    with path.open("a", encoding="utf-8") as fh:
        for key in ALL_OUTPUT_KEYS:
            fh.write(f"{key}={'true' if outputs[key] else 'false'}\n")
        for key in STRING_OUTPUT_KEYS:
            fh.write(f"{key}={report[key]}\n")


def write_summary(path: Path, report: dict) -> None:
    outputs = report["outputs"]
    lines = ["### Change Classification", ""]
    if report["forced_all"]:
        lines.append(
            "Full matrix (`--all`: schedule, manual dispatch, `ci:full` label, or a release pull request): all CI "
            "platforms, steps, and repo-hygiene checks enabled."
        )
        lines.append("")
    else:
        lines.extend(
            [
                "| File | Status | Category | Triggered Checks |",
                "| --- | --- | --- | --- |",
            ]
        )
        for item in report["files"]:
            triggers = ", ".join(f"`{t}`" for t in item["triggers"]) or "*(secret-scan only)*"
            flag = f"{item['status']} (binary)" if item["binary"] else item["status"]
            lines.append(f"| `{item['path']}` | `{flag}` | `{item['category']}` | {triggers} |")
        if not report["files"]:
            lines.append("| *(no changed files)* | — | — | *(none)* |")
        lines.append("")

    lines.extend(
        [
            "**Selected jobs & steps:** "
            + (
                ", ".join(f"`{k}`" for k in ALL_OUTPUT_KEYS if outputs[k] and k not in ("ci_any", "script_tests"))
                or "*(secret-scan only)*"
            ),
            f"**Native cache key:** `{report['native_cache_key']}`",
            f"**Apple (iOS simulator) test modules:** `{report['apple_test_modules'] or '(none)'}`; "
            f"**macOS test modules:** `{report['macos_test_modules'] or '(none)'}`; "
            f"**Native modules:** `{report['native_modules'] or '(none)'}`",
            "",
        ]
    )
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]), help="repository root")
    parser.add_argument("--base", help="base git ref/SHA (used with --head)")
    parser.add_argument("--head", help="head git ref/SHA (used with --base)")
    parser.add_argument("--paths", nargs="*", help="explicit changed file paths (or STATUS\\tpath[\\tbinary])")
    parser.add_argument("--paths-stdin", action="store_true", help="read path specs from stdin (one per line)")
    parser.add_argument(
        "--all",
        action="store_true",
        dest="force_all",
        help="enable every output (workflow_dispatch/schedule/ci:full/release pull request)",
    )
    parser.add_argument("--github-output", help="append key=value lines to this file ($GITHUB_OUTPUT)")
    parser.add_argument("--summary", help="append Markdown classification table to this file ($GITHUB_STEP_SUMMARY)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="print JSON report to stdout")
    parser.add_argument("--verify-repo", action="store_true", help="audit all tracked files and ci.yml paths parity")
    parser.add_argument(
        "--local",
        action="store_true",
        help="classify for ./scripts/ci-local.sh: a ci.yml edit runs no platform job (ci-local never executes ci.yml)",
    )
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()

    if args.verify_repo:
        return verify_repo(repo)

    # Hash HEAD (the checked-out PR merge commit in GitHub Actions) so native caches match what every OS job builds.
    native_cache_key = compute_native_cache_key(repo, ref="HEAD")

    if not (args.force_all or args.paths is not None or args.paths_stdin or (args.base and args.head)):
        parser.error("specify --verify-repo, --all, --base/--head, --paths, or --paths-stdin")

    if args.force_all:
        report = classify_changes([], force_all=True, native_cache_key=native_cache_key)
    elif args.paths is not None:
        report = classify_changes(parse_path_specs(args.paths), native_cache_key=native_cache_key, local=args.local)
    elif args.paths_stdin:
        report = classify_changes(parse_path_specs(sys.stdin), native_cache_key=native_cache_key, local=args.local)
    else:  # --base and --head, checked above
        report = classify_changes(
            git_changed_files(repo, args.base, args.head), native_cache_key=native_cache_key, local=args.local
        )

    if args.github_output:
        write_github_output(Path(args.github_output), report)
    if args.summary:
        write_summary(Path(args.summary), report)

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        for key in ALL_OUTPUT_KEYS:
            print(f"{key}={'true' if report['outputs'][key] else 'false'}")
        for key in STRING_OUTPUT_KEYS:
            print(f"{key}={report[key]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
