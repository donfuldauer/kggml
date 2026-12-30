# GitHub Actions Workflow Triggers & Content Classification

Every GitHub Actions workflow in `.github/workflows/` runs only when the changed content actually requires it.
The canonical rules live in [`scripts/ci/classify_changes.py`](../scripts/ci/classify_changes.py), which uses file-extension
and path regular expressions (plus git deletion/rename and binary detection) and is verified against every tracked file in the
repository by [`scripts/tests/test-classify-changes.sh`](../scripts/tests/test-classify-changes.sh) (`--verify-repo`).

---

## 1. Workflow Overview

| Workflow | Trigger | When It Runs |
| --- | --- | --- |
| [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | `pull_request` (`paths:` filter) + `schedule` (nightly 07:17 UTC) + `workflow_dispatch` | Cross-platform native/JVM/Android/iOS/Windows builds, CTest, Gradle tests, symbol audits, and release dry-run. Skipped completely (0 runners) when no build/code/native/CI files change. When triggered on a PR, its `classify` job gates `linux`, `macos`, and `windows` **and** heavy step groups (`ci_native`, `ci_macos_jvm`, `ci_release_dry_run`, `ci_samples_packaging`, `ci_samples_compile`, `ci_vulkan_desktop`, `ci_apple_device`) independently, leaving cross-compiles, the iOS device slice and the sanitizers to the full matrix (`ci_full`, [CI tiers](#ci-tiers)), restoring prebuilt native binaries / Apple static libraries via `actions/cache@v6` when native files did not change. Draft PRs run nothing. |
| [`.github/workflows/repo-hygiene.yml`](../.github/workflows/repo-hygiene.yml) | `pull_request` + `workflow_dispatch` | Cheap Ubuntu repository audits. Its `classify` job gates `agent-parity`, `workflow-audit` (hosted-runner audit, actionlint + zizmor), `license-audit`, `docs-audit`, `format-audit` (first-party C/C++ `clang-format` and CMake `gersemi` checks), `shell-lint` (ShellCheck + shfmt on first-party shell scripts), `python-lint` (Ruff + mypy on first-party Python scripts), and `script-tests` (and individual script tests inside `script-tests`). `secret-scan` runs in parallel on every ready PR because any commit, file, or commit message can introduce secrets, private keys, oversized blobs, or developer-machine paths, and so do `changelog` (changelog fragment check, [`scripts/ci/release_notes.py`](../scripts/ci/release_notes.py) `check`) and `wrapper-validation` (Gradle wrapper checksums, through the reusable `gradle-wrapper-validation.yml`). Draft PRs run nothing. |
| [`.github/workflows/label.yml`](../.github/workflows/label.yml) | `pull_request` | Applies module, CI, and documentation labels using [`.github/labeler.yml`](../.github/labeler.yml). Skips fork and Dependabot PRs, whose token cannot write labels (`pull_request_target` is restricted on public repositories by default). |
| [`.github/workflows/auto-assign-pr.yml`](../.github/workflows/auto-assign-pr.yml) | `pull_request` (`opened`) | Automatically assigns newly opened PRs (both ready and draft) to the PR author when assignable. Never checks out PR code. Skips fork and Dependabot PRs, whose token cannot assign. |
| [`.github/workflows/auto-approve.yml`](../.github/workflows/auto-approve.yml) | `workflow_run` (`completed`, every workflow a pull request starts), `check_suite` (`completed`), `status` | Approves the repository owner's pull requests, opened from a branch of this repository and not drafts, as the release GitHub App once every check on the head commit is green: [`scripts/ci/auto-approve-pr.sh`](../scripts/ci/auto-approve-pr.sh) evaluates the checks once with `scripts/ci/wait-pr-checks.sh --once --require-ci` (green only when every workflow the push starts has a run, and never for a `[skip ci]` head) and pins the review to the head commit. A new push dismisses it (`main` ruleset) and the next green head is approved again. It is one of the approvals the `main` ruleset requires; CodeRabbit's is still needed as well. Never checks out PR code; `scripts/tests/test_pr_workflows.py` keeps its `workflow_run` list complete. |
| [`.github/workflows/coderabbit-auto-trigger.yml`](../.github/workflows/coderabbit-auto-trigger.yml) | `issue_comment` (`created`, `edited`) | Detects CodeRabbit's `< 10 stars` skip comment on open, non-draft PRs opened from this repository and checks its `Trigger review` checkbox using the repo-scoped `CODERABBIT_TRIGGER_PAT` secret. Never checks out PR code. |
| [`.github/workflows/prepare-release.yml`](../.github/workflows/prepare-release.yml) | `workflow_dispatch` (`main` or `release/<major>.<minor>.x`) | Opens the release pull request (`VERSION_NAME` set to the release version, checked by [`scripts/ci/release_versions.py`](../scripts/ci/release_versions.py)) through the release GitHub App (see [RELEASING.md](RELEASING.md#releasing-a-version)). |
| [`.github/workflows/tag-release.yml`](../.github/workflows/tag-release.yml) | `pull_request` `closed` (merged `prepare-release/v*` pull requests into `main` / `release/*`) | Tags the release pull request's merge commit `v<version>` through the release GitHub App, which starts `release.yml`. |
| [`.github/workflows/release.yml`](../.github/workflows/release.yml) | `push` (`tags: ["v*"]`) + `workflow_dispatch` | Builds, signs, audits, and publishes the Maven Central bundle and draft GitHub release (with the SBOMs; no native assets: the Apple klibs carry their static libraries), then calls `post-release.yml` for an automatic release. Never runs on pull requests. |
| [`.github/workflows/api-docs.yml`](../.github/workflows/api-docs.yml) | `workflow_call` (from `release.yml`) + `workflow_dispatch` (a tag, or empty for the newest release) | Builds the versioned Dokka API reference of a release with [`scripts/ci/api-docs.sh`](../scripts/ci/api-docs.sh) (version label and dropdown; the older releases' sites from their `kggml-api-docs-<version>.zip` release assets), attaches the release's own archive, and deploys the newest release's site to GitHub Pages ([RELEASING.md](RELEASING.md#api-reference)). Never runs on pull requests. |
| [`.github/workflows/post-release.yml`](../.github/workflows/post-release.yml) | `workflow_call` (from `release.yml`) + `workflow_dispatch` (a tag) | Waits until Maven Central serves the release, publishes the GitHub release, deletes a `snapshot-<version>` xcframework pre-release left by nightlies from before #285, opens the pull request that moves `main`'s `LATEST_RELEASE`, documented coordinates and `VERSION_NAME` on, and calls `samples-at-tag.yml`. |
| [`.github/workflows/samples-at-tag.yml`](../.github/workflows/samples-at-tag.yml) | `workflow_call` (from `post-release.yml`) + `workflow_dispatch` (a tag) | Builds both standalone samples of a release tag against that release on Maven Central (`-Pkggml.sdk=central`, [`scripts/ci/samples-at-tag.sh`](../scripts/ci/samples-at-tag.sh); `./scripts/ci-local.sh --only samples-at-tag`), as a user who checks the tag out does: a Linux job (Android, desktop) and a macOS job that also links both samples' iOS frameworks and builds both Xcode apps (`KGGML_SDK=central scripts/ios/build-sample-apps.sh all`) from the Apple klibs alone; on a tag whose samples still fetch XCFrameworks (before #285) the macOS job checks nothing. Report-only: a failure cannot undo the release. |
| [`.github/workflows/snapshot.yml`](../.github/workflows/snapshot.yml) | `workflow_run` (after a **successful** nightly `ci.yml` `schedule` run on `main`) + `workflow_dispatch` (`main`, or any branch with `dry_run`) | Publishes every coordinate at `main`'s `VERSION_NAME` (the next release as a `-SNAPSHOT`) to the Central Portal snapshot repository (skipped when that commit already has a published snapshot, or on a release commit) with [`scripts/ci/publish-snapshot.sh`](../scripts/ci/publish-snapshot.sh); the Apple klibs carry their static libraries, so the snapshot repository alone is complete ([RELEASING.md](RELEASING.md#nightly-snapshots)). Never runs on pull requests. |
| [`.github/workflows/desktop-natives.yml`](../.github/workflows/desktop-natives.yml) | `workflow_call` | Reusable: builds the Linux and Windows desktop runtimes, the engines' desktop libraries (#389) and the Vulkan add-on modules that `release.yml` and `snapshot.yml` bundle into the JVM jars. Never runs on its own. It checks out the caller's own commit; a `commit` input (`snapshot.yml`: the nightly's commit) is built only when it is that commit or one of its ancestors (#352). |
| [`.github/workflows/kggml-drift-audit.yml`](../.github/workflows/kggml-drift-audit.yml) | `schedule` (Mon + Thu 09:00 UTC) + `workflow_dispatch` | Upstream & KMP/Xcode drift audit through the Claude Messages API (workload identity federation). [`scripts/ci/drift_audit.py`](../scripts/ci/drift_audit.py) fixes actionable drift the way the `work-on-issue` skill works an issue, without creating one: branch `chore/drift-audit-<date>`, `./scripts/ci-local.sh` gate, ready PR labelled `drift-audit` with the report, `scripts/ci/wait-pr-checks.sh`, bounded model fixes for CI failures and CodeRabbit threads, `@coderabbitai approve` once all threads are resolved when CodeRabbit is rate-limited or unavailable (never an admin merge; no approval within 15 minutes stops the run `blocked`), merge commit of exactly the approved head (`--match-head-commit`). With nothing actionable the report only goes to the job summary. Needs the `DRIFT_AUDIT_PAT` secret (owner's PAT) so the PR's pushes trigger CI; the job fails when the run stops `blocked`. |
| [`.github/workflows/native-cache.yml`](../.github/workflows/native-cache.yml) | `push` to `main` (the native cache key's paths) + `workflow_dispatch` | Builds and saves, in `main`'s cache scope, the prebuilt native libraries pull requests restore: the Linux and macOS host libraries and the pull request slices of the Apple static libraries, plus the ccache contents ([Native caches](#native-caches)). Tests nothing; stops after a cache lookup when the key is already saved. |
| [`.github/workflows/gradle-wrapper-validation.yml`](../.github/workflows/gradle-wrapper-validation.yml) | `push` to `main` + `schedule` (Mondays 04:53 UTC, before `scorecard.yml`) + `workflow_call` (from `repo-hygiene.yml`) + `workflow_dispatch` | Validates the three committed `gradle-wrapper.jar` files (`gradle/actions/wrapper-validation`) and the wrappers' checksums ([`scripts/ci/verify-gradle-wrappers.sh`](../scripts/ci/verify-gradle-wrappers.sh)). Pull requests run it as `repo-hygiene.yml` job `wrapper-validation`. The push and weekly runs exist for OpenSSF Scorecard's Binary-Artifacts check, which accepts the committed wrapper jars only when the workflow file holding the `gradle/actions/wrapper-validation` step has a successful run on `main`'s latest commit (pull request runs are on the PR head, never on the merge commit), so this must stay the only workflow file with that step (#355). |
| [`.github/workflows/stale.yml`](../.github/workflows/stale.yml) | `schedule` (daily cron) | Marks inactive issues and PRs as stale. Never triggered by file changes. |
| [`.github/workflows/codeql.yml`](../.github/workflows/codeql.yml) | `pull_request` + `schedule` (weekly) + `workflow_dispatch` | CodeQL code scanning: `c-cpp`, `python`, `actions` (no build) on every ready PR and weekly; `java-kotlin` (Gradle JVM compile) weekly / on dispatch; a failed weekly run files a `codeql-failure` issue (`scheduled-report`, #357). Alerts in Security > Code scanning. Its weekly `sast-coverage` job reports OpenSSF Scorecard's SAST count for the last 30 commits of `main` (`scripts/ci/sast_coverage.py report`) and fails on a gap (#265). |
| [`.github/workflows/dependency-review.yml`](../.github/workflows/dependency-review.yml) | `pull_request` (dependency manifests: version catalogs, Gradle scripts and wrappers, workflows, `scripts/ci/requirements-*.txt`) | Fails a PR that adds a dependency with a known high / critical vulnerability (`actions/dependency-review-action`). |
| [`.github/workflows/device-benchmarks.yml`](../.github/workflows/device-benchmarks.yml) | `pull_request` (ready, changes to `kggml-benchmark/`, `kggml-benchmark-app/`, `scripts/bench/` or the workflow; not `kggml-benchmark/results/` or Markdown under `kggml-benchmark/`) + `workflow_dispatch` (suite, models) | Runs the device benchmark harness on an Android emulator (Ubuntu, KVM; [`scripts/bench/run-android-apks.sh`](../scripts/bench/run-android-apks.sh), the Sauce Labs Espresso path), the iOS simulator and the macOS JVM ([`scripts/bench/run-apple-benchmark.sh`](../scripts/bench/run-apple-benchmark.sh)), and packages the iOS app + XCUITest runner `.ipa` pair for Sauce Labs ([`scripts/bench/package-ios-xcuitest.sh`](../scripts/bench/package-ios-xcuitest.sh)). Reports, the `.ipa` pair and the job summary are uploaded ([`kggml-benchmark/README.md`](../kggml-benchmark/README.md)). |
| [`.github/workflows/benchmarks.yml`](../.github/workflows/benchmarks.yml) | `schedule` (nightly 08:43 UTC, after the `ci.yml` nightly) + `workflow_dispatch` (`set`: `ci` or `extended`) + `pull_request` `labeled` (`ci:bench` only) | The performance regression suite on `ubuntu-latest` and `macos-latest`, CPU only ([`scripts/ci/benchmark.py`](../scripts/ci/benchmark.py), [`benchmarks/README.md`](../benchmarks/README.md)); the nightly run records the reports on the `benchmark-data` branch and fails on a confirmed regression. Never required for a merge (see [Benchmarks](#benchmarks-benchmarksyml)). |
| [`.github/workflows/osv-scanner.yml`](../.github/workflows/osv-scanner.yml) | `schedule` (nightly) + `workflow_dispatch` | Report-only OSV lookup of the pinned native submodule commits ([`scripts/ci/osv-scan.sh`](../scripts/ci/osv-scan.sh)); advisories in the job summary. |
| [`.github/workflows/scorecard.yml`](../.github/workflows/scorecard.yml) | `schedule` (weekly) + `branch_protection_rule` + `workflow_dispatch` | OpenSSF Scorecard: publishes the README badge's score and uploads the findings to code scanning. |

Full-matrix runs (`--all`, enabling every platform and step, `ci_full`) run automatically on:
- Nightly `schedule` (`17 7 * * *` UTC on `main`; minute 17 because GitHub delays and drops scheduled runs most on the hour), which keeps Windows, full native CTest, Android NDK + GPU add-ons, the cross-compiles, release dry-runs, sample packaging, the sanitizers, and `main`-branch native caches warm for PRs. A failed nightly files an issue (job `nightly-report`, see [CI tiers](#ci-tiers)).
- Manual `workflow_dispatch` of `ci.yml` or `repo-hygiene.yml`.
- Any PR carrying the `ci:full` label.
- Every release pull request (head branch `prepare-release/v*`, opened by `prepare-release.yml`): nothing reaches Maven Central without the full matrix passing on the release commit.

### CI tiers

A pull request runs the **fast tier**; the expensive checks that rarely break run in the **full matrix** above. Typical
pull requests then take about 20–30 minutes instead of 40–85 (macOS, the slowest job, was dominated by building every
Apple slice and packaging the samples, not by tests).

| Tier | When | What |
| --- | --- | --- |
| Fast (every ready PR, by the classifier's platform routing) | Every PR | Lint, `check` (`commonTest`, `jvmTest`, Android host tests, Kotlin ABI, BOM, coverage), the samples compiled against library changes (`ci_samples_compile`); on `ci_native`: host native builds + CTest + pin / linkage / C ABI audits + `clang-tidy`, the Android NDK build of the runtime and the changed engines / GPU add-ons (`native_modules`), the iOS CPU variants; macOS: the **simulator and macOS slices** of the Apple static libraries (`KGGML_APPLE_PRESETS`), `iosSimulatorArm64Test` of the changed modules and their dependents (`apple_test_modules`), `macosArm64Test` only for macOS-specific sources and native code (`macos_test_modules`), the macOS whisper symbol audit, the duplicate-ggml link test, the Apple klib ABI check ([Module scoping](#module-scoping)); Windows: the x64 native build + CTest + hardening audit + `jvmTest` |
| Fast, only when the PR changes them | `ci_release_dry_run`: release tooling (`KggmlPublishingPlugin.kt`, `kggml-bom/**`, `stage-release.sh`, `verify_release.py`, `verify-api-docs.sh`, `sbom.py`, Dokka pages, glibc-baseline scripts); `ci_samples_packaging`: `samples/**`, manifests, `consumer-rules.pro`, `build-sample-apps.sh`; `ci_vulkan_desktop`: `kggml-runtime-vulkan/native/**`, `audit-gpu-addon.sh` | The release dry-run (+ glibc-baseline build); sample checks, APKs, desktop tests, iOS framework links + audits, sample iOS simulator tests and Xcode apps, the minimal sample's macOS executable (test + audit); the desktop Vulkan add-on (Linux lavapipe, Windows module) |
| Full matrix (`ci_full`) | Nightly, `workflow_dispatch`, `ci:full` label, release PRs | Everything above for every module (no [module scoping](#module-scoping)), plus the `linux-aarch64` cross-compile under QEMU, the `windows-arm64` cross-compiles, the iOS device slice (`iosArm64`) of every Apple static library, the glibc-baseline build, and the `sanitizers` job |

`ci.yml` and unclassified files still fail safe to every step flag (not `ci_full`), so a workflow edit exercises every
step a pull request can run. Add `ci:full` to a pull request that changes something only the full matrix exercises (a
cross-compile toolchain, the iOS device build) or that you want checked end to end before it merges.

**Nightly failures.** A pull request can now merge a breakage only the full matrix sees (an iOS device link, a
Windows ARM64 compile, a sanitizer finding). When a job of the nightly run fails or hits its time limit, the `nightly-report` job
([`scripts/ci/report-nightly-failure.sh`](../scripts/ci/report-nightly-failure.sh), test
`scripts/tests/test-report-nightly-failure.sh`) opens an issue labelled `nightly-failure`, `infra:ci` and
`priority:high` listing the failed jobs and the pull requests merged since the last green nightly, or comments on the
one already open. Fix it before the next release: the release pull request runs the same matrix and cannot merge while
it fails.

---

## 2. Primary Content Classification (`ci.yml` Triggers & Platform Routing)

Rules are evaluated in order from most specific to most general in `scripts/ci/classify_changes.py`.
`.github/workflows/ci.yml`'s `on.pull_request.paths:` filter mirrors the union of every category that requires at least one
platform, and `--verify-repo` enforces 100% parity across all tracked files.

| Category | Extension / Path Regex | `ci.yml` Runners |
| --- | --- | --- |
| `api-reference-docs` | `kggml-*/Module.md`, `docs/api/**` (Dokka overview pages; re-included by `ci.yml`'s `paths:`) | `linux` |
| `docs-markdown` | `(?i)\.md$` | None |
| `benchmark-tooling-and-data` | `scripts/bench/**`, `.sauce/**`, `kggml-benchmark/results/**`, `kggml-runtime/profiles/**` | None in `ci.yml`. `scripts/bench/**` starts `device-benchmarks.yml`; `scripts/bench/{aggregate_profiles,collect_results,bench_rules}.py`, `kggml-benchmark/results/**` and `kggml-runtime/profiles/**` start `test-aggregate-profiles.sh` (script-tests); `.sauce/**` starts neither (checked only by a Sauce Labs run) |
| `benchmark-manifest` | `^benchmarks/models\.json$` (the benchmark model manifest, #288) | None in `ci.yml`: `license-audit` and `test-benchmark.sh` (script-tests) |
| `benchmarks-module` | `^benchmarks/` (the unpublished `:benchmarks` harness's Kotlin and Gradle files; JVM + Android, no Apple targets; `benchmarks/README.md` stays `docs-markdown`) | `linux` (the Linux job's `check` compiles it and runs its `jvmTest`) |
| `docs-tree` | `^docs/` | None |
| `agent-harness-config` | `^\.(?:agents\|antigravity\|claude\|codex\|gemini)/` | None |
| `license-notice` | `^(?:LICENSE\|NOTICE)$` | None |
| `repo-metadata-config` | `.gitignore`, `.git-blame-ignore-revs`, `.coderabbit.yaml`, `.gitleaks.toml`, `.githooks/**`, `.github/ISSUE_TEMPLATE/**`, `.github/dependabot.y(a)ml`, `.github/labeler.y(a)ml`, `.github/CODEOWNERS`, `.github/FUNDING.y(a)ml`, `.github/actionlint.y(a)ml`, `.github/zizmor.y(a)ml`, `.clang-format`, `.gersemirc`, `.shellcheckrc`, `ruff.toml`, `mypy.ini` | None |
| `kotlin-lint-config` | `.editorconfig`, `config/detekt/**`, `kggml-*/detekt-baseline.xml`, `scripts/ci/lint.sh` | `linux` |
| `workflow-ci` | `^\.github/(?:workflows/ci\.yml\|actions/.*)$` | `linux`, `macos`, `windows` |
| `workflow-ci-triggers` | `ci.yml` when the diff (from the merge base, `--base`/`--head` only) touches nothing but trigger settings that never change what a pull request's jobs do: the `on.pull_request.paths` list (e.g. excluding a new non-CI script), the `on.schedule` and `on.workflow_dispatch` blocks (e.g. moving the nightly cron), and comment lines inside `on:`; any other edit (jobs, `on.pull_request.types`, a new trigger, comments outside `on:`), or `--paths` input without a base, stays `workflow-ci` | None (classifier tests + workflow audit) |
| `workflow-non-ci` | `^\.github/workflows/.*\.ya?ml$` (all other workflows) | None |
| `scripts-test-sample-sdk` | `^scripts/tests/test-sample-sdk\.sh$` (run only by the Ubuntu job's sample packaging steps, `ci_samples_packaging`) | `linux` |
| `scripts-test-failed-tests` | `^scripts/tests/test-failed-tests-not-cached\.sh$` (run by the Ubuntu job after `./gradlew check`) | `linux` |
| `scripts-hygiene-and-local` | `scripts/tests/**`, `scripts/{ci-local,install-git-hooks,sync-agent-mirrors,verify-agent-parity,issue-status,issue-milestone}.sh`, `scripts/ci/{audit-minimal-sample.sh,verify-docs.sh,verify_docs.py,verify-licenses.sh,verify-hosted-runners.sh,audit-history.sh,wait-pr-checks.sh,auto-approve-pr.sh,pr_workflows.py,sast_coverage.py,run-android-instrumented.sh,check-clang-format.sh,lint-shell.sh,lint-workflows.sh,requirements-shell-lint.txt,requirements-workflow-lint.txt,setup/shell-lint-venv.sh,setup/workflow-lint-venv.sh,lint-python.sh,requirements-python-lint.txt,setup/python-lint-venv.sh,check-cmake-format.sh,requirements-cmake-format.txt,setup/cmake-format-venv.sh,upload-central-bundle.sh,publish-snapshot.sh,release_versions.py,drift_audit.py,api-docs.sh,dokka-versioning.init.gradle,benchmark.py}` | None |
| `scripts-ci-classifier` | `^scripts/ci/classify_changes\.py$` | `linux` |
| `scripts-ci-linux-only` | `scripts/ci/setup/linux.sh`, `.clang-tidy`, `scripts/ci/{clang-tidy,check-jni-critical}.sh`, `scripts/ci/coverage.sh`, `scripts/ci/coverage-floor.env`, `scripts/ci/native-{sanitizers,coverage}.sh`, `scripts/ci/sanitizers/*`, `scripts/ci/audit-android-linkage.sh`, `scripts/ci/native-size-report.sh`, `scripts/ci/native_size_report.py`, `scripts/ci/native-size-budget.txt`, `scripts/ci/android-lint.sh`, `scripts/ci/check-c-abi.sh`, `scripts/ci/verify-{whisper,llama,diffusion}-pin.sh`, `kggml-*/native/scripts/build-android.sh` | `linux` |
| `scripts-ci-macos-only` | `scripts/ci/setup/macos.sh`, `scripts/ci/check-kotlin-abi.sh`, `scripts/ios/*.sh`, `scripts/ci/audit-apple-single-ggml.sh`, `kggml-runtime/native/scripts/apple-static-lib.sh`, `kggml-runtime/native/cmake/kggml-prelink-apple.sh`, `kggml-*/native/scripts/build-apple-static.sh` | `macos` |
| `scripts-ci-windows-only` | `scripts/ci/setup/windows.ps1`, `kggml-runtime/native/scripts/build-windows-arm64.cmd`, `gradlew.bat`, `.*\.(ps1\|cmd\|bat)$` | `windows` |
| `scripts-ci-linux-macos` | `scripts/ci/verify-ggml-pin.sh`, `scripts/ci/audit-{host,whisper,llama,diffusion,upscaler,transcribe}-linkage.sh`, `scripts/ci/audit-hardening.sh`, `scripts/ci/stage-release.sh`, `scripts/ci/verify-api-docs.sh`, `scripts/ci/verify_release.py`, `kggml-*/native/scripts/build-host.sh` (except `kggml-runtime-vulkan`) | `linux`, `macos` |
| `scripts-ci-linux-windows` | `scripts/ci/check_native_arch.py`, `scripts/ci/audit_pe_linkage.py`, `scripts/ci/python.sh`, `scripts/ci/audit-gpu-addon.sh`, `kggml-runtime-vulkan/native/scripts/build-host.sh` (desktop Vulkan add-on: Linux build, Windows staging; #92) | `linux`, `windows` |
| `scripts-ci-all-platforms` | Any new `scripts/ci/*` (fail-safe) | `linux`, `macos`, `windows` |
| `scripts-gradle-mirror` | `^scripts/gradle/`, `^scripts/install-gradle-mirror\.sh$` (the Maven Central mirror Gradle init script and its installer, used by every CI Gradle build and by cloud agent sessions) | Linux, macOS, Windows |
| `scripts-dev-other` | `^scripts/[^/]+\.sh$` (other top-level helper scripts) | None |
| `apple-ios-sources` | `^(.+/)?src/(ios\|apple\|macos)[A-Za-z0-9]*(Main\|Test)/` | `macos` |
| `apple-cinterop-and-xcode` | `\.(def\|swift\|pbxproj\|plist\|xcscheme\|xcworkspacedata\|xib\|storyboard\|entitlements\|metal\|m\|mm)$` or `^(samples/[^/]+\|kggml-benchmark)/iosApp/` | `macos` |
| `android-sources-and-config` | `^(.+/)?src/android(Main\|UnitTest\|HostTest\|SharedTest\|InstrumentedTest\|DeviceTest)/`, `^samples/[^/]+/androidApp/`, `AndroidManifest.xml`, `consumer-rules.pro`, `robolectric.properties` | `linux` |
| `linux-android-native-only` | `kggml-runtime-opencl/native/**`, `aarch64-linux-gnu.cmake`, `kggml-*/native/jni/*.map` | `linux` |
| `vulkan-addon-native` | `kggml-runtime-vulkan/native/**` (Android + desktop Linux on Ubuntu, desktop Windows x64 on Windows; #92) | `linux`, `windows` |
| `windows-native-toolchain` | `kggml-runtime/native/cmake/toolchains/arm64-windows-llvm.cmake` | `windows` |
| `docs-snippets-sources` | `^docs-snippets/src/` (compiled in Linux `./gradlew check`) | `linux` |
| `kotlin-abi-dumps` | `^kggml-[^/]+/api/` (Kotlin ABI reference dumps: `checkKotlinAbi` in Linux `./gradlew check`, full klib check in the macOS job) | `linux`, `macos` |
| `gradle-build-system` | `\.(kts\|gradle\|groovy\|properties\|xml\|toml)$`, `(?:^\|/)gradle/**`, `build-logic/**` (incl. convention plugin `.kt`), `(?:^\|/)gradlew` | `linux`, `macos`, `windows` |
| `architecture-tests` | `architecture-tests/src/` (Konsist rules over the sources; the Linux job's `check` runs them) | `linux` |
| `kotlin-jvm-jni-desktop` | `src/(jvm\|jvmCommon\|jni\|desktop)(Main\|Test)/`, `integration-tests/src/`, `\.java$` | `linux`, `macos`, `windows` |
| `kotlin-common` | `src/common(Main\|Test)/`, other `\.kt$` (Linux JVM/Android + macOS K/N & iOS; Windows deferred to nightly) | `linux`, `macos` |
| `native-cpp-cmake-submodules` | `\.(c\|cc\|cpp\|cxx\|h\|hh\|hpp\|hxx\|inl\|cl\|comp\|glsl\|s\|S\|asm\|cmake)$`, `*.cmake.in`, `CMakeLists.txt`, `CMakePresets.json`, `.gitmodules`, `kggml-*/native/**` | `linux`, `macos`, `windows` |
| `unclassified-failsafe` | Any path matching none of the rules above | `linux`, `macos`, `windows` |

---

## 3. Step-Level Gating & Prebuilt Native Caching (`ci.yml`)

Within each selected OS job, `classify_changes.py` emits the step flags below plus a deterministic `native_cache_key` (16-char SHA-256 of `git ls-tree -r HEAD` across `.gitmodules`, `gradle.properties`, and `kggml-{runtime,whisper,llama,diffusion}/native`, excluding `*.md`):

| Output | Controls | Triggered By |
| --- | --- | --- |
| `ci_native` | Full native C/C++ rebuilds, upstream pin checks, CTest (plus the iOS CPU static variant build `scripts/ci/test-cpu-static-variants.sh` on Ubuntu and macOS), `clang-tidy` on first-party C++ + JNI critical-region check, dynamic linkage audits, full Android NDK + Vulkan/OpenCL add-ons, and Apple static library builds of the slices the run needs (`build/native-apple`, `KGGML_APPLE_PRESETS`; only archives no cache entry provided) | `native-cpp-cmake-submodules`, `linux-android-native-only`, `vulkan-addon-native`, `windows-native-toolchain`, `.metal`/`.m`/`.mm`, `kggml-*/native/scripts/**`, `scripts/ios/build-apple-static.sh`, `scripts/ci/audit-apple-single-ggml.sh`, `scripts/ci/setup/*`, pin/linkage/GPU/arch/CPU-variant scripts, `.clang-tidy`, `scripts/ci/{clang-tidy,check-jni-critical}.sh`, `ci.yml`, unclassified |
| `ci_macos_jvm` | macOS host dylibs + desktop `jvmTest` on `macos` (the samples' `desktopTest` now runs with `ci_samples_packaging` only; skipped on pure `commonMain` or iOS-only PRs, where `macos` focuses on `macosArm64Test` and `iosSimulatorArm64Test`) | `ci_native` (when `macos` runs), `kotlin-jvm-jni-desktop`, `gradle-build-system`, `scripts-ci-all-platforms`, host/linkage scripts in `scripts-ci-linux-macos`, `ci.yml`, unclassified |
| `ci_release_dry_run` | Signed Maven Central staging dry-run (`scripts/ci/stage-release.sh --dry-run` + `verify_release.py`; on macOS it also checks every Apple klib of the runtime and the engines carries its static library) on Linux and macOS | Release tooling only: `build-logic/.../KggmlPublishingPlugin.kt`, `kggml-bom/**`, `scripts/ci/stage-release.sh`, `scripts/ci/verify-api-docs.sh` (Dokka API reference), `scripts/ci/verify_release.py`, `scripts/ci/sbom.py`, the Dokka overview pages (`kggml-*/Module.md`, `docs/api/**`), the glibc-baseline scripts, `ci.yml`, unclassified. Other Gradle, native and source changes leave it to the full matrix ([CI tiers](#ci-tiers)) |
| `ci_samples_packaging` | Sample `check` (incl. `verifyMinimalDependencies`), `scripts/tests/test-sample-sdk.sh`, Android debug APKs (whisper-only-minimal's with its native libraries built and packaged, `-Pkggml.bundleNative=true`), desktop jar, `iosSimulatorArm64Test`, iOS framework links with two audits of the linked frameworks on macOS (`scripts/ci/audit-minimal-sample.sh ios`: `WhisperOnlyMinimal.framework` holds one ggml, the whisper symbols and no llama / `libmtmd` / stable-diffusion symbol; `scripts/ci/audit-apple-single-ggml.sh`: the showcase's `KggmlShowcase.framework`, every engine linked, holds exactly one ggml), the `whisper-only-minimal` Kotlin/Native macOS command-line executable (`macosArm64Test` transcribing whisper.cpp's `samples/jfk.wav`, then `scripts/ci/audit-minimal-sample.sh macos`: one ggml, whisper, no llama / `libmtmd` / stable-diffusion symbol; #372), and both Xcode sample apps (`scripts/ios/build-sample-apps.sh all`), all against this checkout (`-Pkggml.sdk=checkout`, [RELEASING.md](RELEASING.md#the-samples-kggml-version)) | Any buildable file under `samples/**`, `AndroidManifest.xml`, `consumer-rules.pro`, `scripts/ios/build-sample-apps.sh`, `ci.yml`, unclassified (no longer `ci_native` or `ci_release_dry_run`: those leave sample packaging to the full matrix) |
| `ci_samples_compile` | Linux only, when `ci_samples_packaging` is off: `compileAllTargets -Pkggml.sdk=checkout` in both samples (every Kotlin compilation, main and test, without running or packaging anything), so a library API change that breaks a sample fails its pull request | the published libraries' main sources (`kggml-*/src/*Main/**`, not `kggml-test-support`) of a source set Linux builds (not iOS / macOS-only ones) |
| `ci_full` | The full-matrix-only steps: `linux-aarch64` cross-compile under QEMU, `windows-arm64` cross-compiles, the glibc-baseline build (also on `ci_release_dry_run`); with `ci_full` every other flag is on too | `--all` only (nightly, `workflow_dispatch`, `ci:full`, release PRs); never a diff |
| `ci_vulkan_desktop` | The desktop Vulkan add-on: Linux module + JVM test on Mesa lavapipe, Windows x64 module build + CPU-fallback test (Vulkan SDK) | `kggml-runtime-vulkan/native/**`, `scripts/ci/audit-gpu-addon.sh`, `ci.yml`, unclassified |
| `ci_apple_device` | The iOS device slice (`ios-device` preset, `iosArm64`) of the Apple static libraries, needed to publish or link it; without it the Apple klib ABI check runs without `-Pkggml.requireNative=true` (the ABI does not depend on the embedded archive) and the Apple static cache entry is saved with a `-pr` suffix (restoring the every-slice entry of the same sources first) | `ci_release_dry_run` or `ci_samples_packaging` |
| `apple_test_modules` | The Gradle projects whose `iosSimulatorArm64Test` the macOS job runs (`all`, a list such as `:kggml-llama`, or empty), the Apple klib ABI check and iOS framework compile (any non-empty value), and whether the Apple static libraries are needed at all | [Module scoping](#module-scoping) |
| `macos_test_modules` | The Gradle projects whose `macosArm64Test` the macOS job runs, and the macOS whisper symbol audit (when it holds `:kggml-whisper`) | [Module scoping](#module-scoping): macOS-specific source sets (`apple*`, `macos*`, `native*`), cinterop and native code only |
| `native_modules` | Which native libraries the Android NDK step builds after the runtime ([`scripts/ci/build-android-natives.sh`](../scripts/ci/build-android-natives.sh)): `all`, or some of `whisper llama diffusion upscaler transcribe vulkan opencl` | The `native/` tree of an engine or GPU add-on names that module (`kggml-diffusion/native/` also names `upscaler`, which builds from its stable-diffusion.cpp submodule and scripts, #292); the runtime's, and any other `ci_native` file, gives `all` |
| `native_cache_key` | Exact `actions/cache@v6` key suffix for prebuilt Linux/macOS/Windows host libs, Android minimal jniLibs (`runtime` + `whisper`), and the Apple static libraries (`build/native-apple`, cache key prefix `kggml-native-apple-static-v1`) | Always emitted; on a cache miss when `ci_native == false`, the runner automatically performs a minimal native build (skipping CTest and unrelated cross-compiles) so `-Pkggml.requireNative=true` still passes and warms the cache |

### Module scoping

A change inside one module needs that module's tests and native build, and those of the modules built on it, not
every module's. `classify_changes.py` maps each changed file under `kggml-<module>/` to its project and its dependents
(`APPLE_PROJECT_DEPENDENTS`: `:kggml-core-api` → runtime and model manager; `:kggml-runtime` → the engines, the GPU
add-ons and `:kggml-test-support`; `:kggml-test-support` → the engines; `--verify-repo` fails on a `kggml-*` project
missing from it):

- **Apple tests.** Shared and Apple Kotlin (`common*`, `apple*`, `ios*`, `macos*`, `native*` source sets), cinterop
  definitions, the klib ABI dump and native code run `iosSimulatorArm64Test` of the scoped projects. `macosArm64Test`
  runs only for macOS-specific sources and native code: shared Kotlin behaves the same on the iOS simulator, and the
  full matrix runs both. JVM, JNI, desktop and Android source sets and the JVM / Android ABI dumps need no Apple test;
  when nothing else is left for macOS (no native build, macOS JVM test or packaging), the macOS job does not run.
- **Android natives.** An engine's or GPU add-on's `native/` tree builds the runtime (always: everything links its
  ggml; ccache makes it cheap) plus that module; the runtime's own native code builds everything.
- **Everything else** a platform job needs (a build file, `ci.yml`, a CI script, an unclassified file) scopes to
  `all`, and the full matrix (`--all`) always does.
- The unpublished benchmark harness (`kggml-benchmark/`, `kggml-benchmark-app/`) outside its Apple source sets runs
  on Linux only and compiles no sample: nothing published depends on it, and its tests only run with
  `-Pkggml.benchmark=true`.

### Native caches

Pull requests that leave native code alone restore the prebuilt libraries keyed on `native_cache_key`. A cache entry is
readable by a pull request when it was saved by that pull request or on `main`. On `main`,
[`native-cache.yml`](../.github/workflows/native-cache.yml) builds and saves them after every push that changes the key's
paths (its `on.push.paths`, checked against `NATIVE_CACHE_TREE_PATHS` by `--verify-repo`), with
[`scripts/ci/build-native-cache.sh`](../scripts/ci/build-native-cache.sh): the Linux and macOS host libraries, and
the pull request slices of the Apple static libraries under ci.yml's `-pr` key. The nightly full matrix still saves
the every-slice Apple entry. Before it existed only the nightly saved them, while the key changed several times a day,
so almost every pull request rebuilt the Apple static libraries (~20 minutes on macOS).

A cache miss still builds what is missing, with ccache on Linux and macOS (ccache-action keys `ci-linux` and
`ci-macos`, also saved on `main`). The macOS host builds use Ninja and read `CMAKE_<LANG>_COMPILER_LAUNCHER`; the Apple
static libraries use the Xcode generator, which ignores it, so `KGGML_APPLE_CCACHE=1` makes
`kggml-runtime/native/scripts/apple-static-lib.sh` point Xcode's `CC` / `CXX` at ccache wrappers (only ccache's own
settings change, never the compile flags). Local and release builds leave it unset. Each Apple engine build needs the
runtime's CMake build tree, not just its archive, so the Apple libraries are cached as one entry rather than per
module.

### Kotlin lint (ktlint + Detekt)

The Linux job runs [`scripts/ci/lint.sh`](../scripts/ci/lint.sh) (`./gradlew spotlessCheck detekt detektMainJvm`) right after Gradle
is set up, before any native build, so a formatting error or a new Detekt finding fails within minutes; `./gradlew
check` runs both again. Spotless formats the SDK modules, `:integration-tests`, `:docs-snippets`, the root scripts and
`build-logic` with ktlint ([`.editorconfig`](../.editorconfig)); Detekt checks every source set (tests included) of
the SDK modules, `:kggml-test-support`, `:integration-tests`, `:architecture-tests` and `:docs-snippets` with
[`config/detekt/detekt.yml`](../config/detekt/detekt.yml) and each module's `detekt-baseline.xml`, and `detektMainJvm`
re-runs it on the JVM main compilation with type resolution (the rules that need types: `IgnoredReturnValue`,
`UnsafeCallOnNullableType`, `InjectDispatcher`, ...; baseline `detekt-baseline-main.xml`). The two standalone sample
builds apply the same Spotless and Detekt setup in their own `check`, and `kggml-showcase` adds the
[Compose rules](https://mrmans0n.github.io/compose-rules/) with [`config/detekt/compose.yml`](../config/detekt/compose.yml).
The one-time reformat commits are listed in [`.git-blame-ignore-revs`](../.git-blame-ignore-revs) (`git config blame.ignoreRevsFile
.git-blame-ignore-revs`). Locally: `./scripts/ci-local.sh --only lint`; fix formatting with `./gradlew spotlessApply`.

### Dependency hygiene (`buildHealth`)

`scripts/ci/lint.sh` also runs `./gradlew buildHealth`: the
[Dependency Analysis Gradle Plugin](https://github.com/autonomousapps/dependency-analysis-gradle-plugin) fails on an
unused dependency, an `implementation` dependency that should be `api` (or the reverse) and a used-but-undeclared
transitive one, in the published modules' main source sets (what reaches the POMs). Scope and gaps (DAGP 3.21 with
Kotlin Multiplatform): only the JVM and Android variants are analysed (bytecode), not the Kotlin/Native klibs (the
klib ABI dumps cover their public API); a `commonMain` dependency that only the module's tests use counts as used;
KMP test source sets are not checked (their advice is unreliable: kotlin-test's per-platform JUnit capability, the
Android test runner's transitives). `:kggml-runtime` stays `api` in the engines and GPU add-ons on purpose (an app
depending on one engine also reaches the runtime's API, as `whisper-only-minimal` does), so that one advice is
excluded in the root `build.gradle.kts`.

### SBOM

The release dry-run (`ci_release_dry_run`) also builds and validates a CycloneDX SBOM per published module
(`build/kggml-sbom/`); see [RELEASING.md](RELEASING.md#sbom).

### Security scanning (CodeQL, dependency review, OSV, Scorecard)

Four workflows look for security problems rather than code quality, none of them a merge gate by design except
dependency review: [`codeql.yml`](../.github/workflows/codeql.yml) (code scanning alerts, `security-and-quality`
queries; the Kotlin analysis needs a Gradle compile, so it runs weekly), [`dependency-review.yml`](../.github/workflows/dependency-review.yml)
(fails a PR that adds a dependency with a known high / critical vulnerability), [`osv-scanner.yml`](../.github/workflows/osv-scanner.yml)
and [`scorecard.yml`](../.github/workflows/scorecard.yml). Dependabot deliberately does not track the git submodules,
so [`scripts/ci/osv-scan.sh`](../scripts/ci/osv-scan.sh) asks [OSV](https://osv.dev) about each pinned submodule commit
every night (report-only; `--fail` to fail; `./scripts/ci-local.sh` step `pin` runs it too, and
`scripts/tests/test-osv-scan.sh` tests it without the network). A reported advisory is fixed by updating that pin.
CodeQL and Scorecard need GitHub's services, so they have no local equivalent.

**CodeQL C/C++ style queries (#354).** The `c-cpp` analysis runs without a build (`build-mode: none`), so CodeQL
misreads GoogleTest `TEST` / `ASSERT_*` bodies and `JNIEXPORT … JNICALL` functions and reports their locals and
parameters as globals. `codeql.yml` therefore filters out the three code-quality queries that only fire on that
misparse (`cpp/short-global-name`, `cpp/local-variable-hides-global-variable`, `cpp/unused-static-variable`) with
`query-filters` in its init step's `config`; all security queries and the other quality queries still run on every
first-party C/C++ file, and clang-tidy plus `-Wshadow` / `-Wunused` under `KGGML_WERROR` cover real file-scope
variables. A query is excluded only when its alerts are such misparses, never a security query.

**CodeQL java-kotlin and new Kotlin releases (#357, #465).** CodeQL's Kotlin extractor runs as a compiler plugin.
The job first compiles the pure Kotlin `:kggml-core-api` module in isolation. If that fails,
[`scripts/ci/codeql-kotlin-diagnose.sh`](../scripts/ci/codeql-kotlin-diagnose.sh) checks the Java database for
an unsupported Kotlin version diagnostic. Only that diagnostic lets the job succeed without
analysing the incomplete database. A warning and the run summary identify the Kotlin version and the missing JVM
coverage. The other languages still run. Every weekly or manual run retries the JVM build, so scanning resumes
automatically when the extractor supports the project's compiler. All other build and analysis failures still fail CI.
For JVM failures the comparison starts with the last green weekly run that completed JVM analysis. A skipped scan
cannot establish that baseline. The `scheduled-report` job runs `scripts/ci/report-nightly-failure.sh` with
`WORKFLOW=codeql.yml`, which opens an issue labelled
`codeql-failure`, `infra:ci` and `priority:medium` (or comments on the open one), so a broken scan is noticed within a
week.

Scorecard's SAST check counts a commit of `main` as checked when the pull request that merged it has a completed
`CodeQL` code scanning check run on its head (commits pushed without a pull request are skipped; the `main` ruleset
lets only the owner do that). Two things keep every merged pull request covered (#265), and
[`scripts/ci/sast_coverage.py`](../scripts/ci/sast_coverage.py) `audit` checks both on every PR that touches a workflow
(`workflow-audit`; `./scripts/ci-local.sh` steps `sast`, `sast-test`):

- `codeql.yml` runs on `pull_request` (`opened`, `synchronize`, `reopened`, `ready_for_review`) with no branches or
  paths filter, and its pull request job skips only drafts;
- no workflow opens a pull request with its `GITHUB_TOKEN`, which starts no `pull_request` workflow: the release
  pull requests (`prepare-release.yml`, `post-release.yml`) use the release App token and the drift audit
  `DRIFT_AUDIT_PAT` (without it, it opens none).

The weekly `sast-coverage` job of `codeql.yml` (also `python3 scripts/ci/sast_coverage.py report --repo
donfuldauer/kggml`, needs `gh`) lists Scorecard's count for the last 30 commits of `main` and fails when a merged pull
request has no CodeQL check run. The 8 commits Scorecard first found unchecked (alert 12) came from #222 and #225,
merged before `codeql.yml` existed (#224).

### Android Lint

[`scripts/ci/android-lint.sh`](../scripts/ci/android-lint.sh) runs Android Lint on every library module of the root
build (the KMP Android library plugin runs lint only with `com.android.lint` applied, which
`KggmlKmpLibraryPlugin.kt` does: the `androidMain` variant and the JVM target) and on both standalone sample builds
(shared module and `:androidApp`), with every warning an error. It runs early in the Ubuntu job and in
`./scripts/ci-local.sh` step `android`; `check` runs lint too. The library modules had no finding when lint was
enabled; the only baseline is `samples/whisper-only-minimal/androidApp/lint-baseline.xml` (literal strings set on
`android.widget` views by the platform-UI-only sample). The checks that matter most here: `NewApi` (minSdk 26 against
the API 28+ GPU add-ons), manifest / `uses-native-library`, and the JNI / `UnsafeDynamicallyLoadedCode` checks on the
native loaders. Version-currency checks (`GradleDependency`, `NewerVersionAvailable`, ...) are off: Dependabot owns
those.

### Native warnings as errors (`KGGML_WERROR`)

Kggml's own C/C++ sources (runtime, engines, JNI bridges, CTest suites) compile with `KGGML_WARNING_FLAGS` from
[`kggml-runtime/native/cmake/kggml-common.cmake`](../kggml-runtime/native/cmake/kggml-common.cmake): `-Wall -Wextra
-Wpedantic -Wshadow -Wcast-qual -Wformat=2 -Wimplicit-fallthrough -Wnon-virtual-dtor`, plus `-Wnull-dereference` on
Clang only (GCC's reports false positives in inlined libstdc++ code), and `/W4` on MSVC and clang-cl. Shipped code
(libraries and JNI bridges, `KGGML_LIBRARY_WARNING_FLAGS`) adds `-Wconversion -Wsign-conversion`; the test suites,
which index vectors with `int` loop counters, do not.
The CMake option `KGGML_WERROR` adds `-Werror` (`/WX`). It is off by default, so a newer compiler
never breaks a consumer's build, and `ci.yml` (workflow-level `env`) and `scripts/ci-local.sh` turn it on with the
environment variable `KGGML_WERROR=1`, which every CMake configure reads, Gradle-started and preset builds included; the
variable overrides a cached value, so a reused build tree follows it (`KGGML_WERROR=0` turns it off). Upstream code is
never affected: the flags are set per first-party target or source file, and the vendored include directories (ggml,
whisper.cpp, llama.cpp + `mtmd`, stable-diffusion.cpp) are `SYSTEM`, so their headers do not warn in our sources.
[`scripts/tests/test-native-werror.sh`](../scripts/tests/test-native-werror.sh) (script test `test_native_werror`)
proves a seeded warning fails only with the switch on and that upstream sources and `SYSTEM` headers stay silent.

With `KGGML_WERROR=1` the host build scripts (`kggml-*/native/scripts/build-host.sh`, the `native` step and the CI
host builds) also configure with CMake's developer checks, chosen by
[`scripts/ci/cmake-dev-checks.sh`](../scripts/ci/cmake-dev-checks.sh) for the CMake on `PATH`: `-Wuninitialized
-Werror=author -Wno-error=non-target-directive` on CMake 4.5 and later, which renamed the options and deprecates the
old spellings (a deprecation `gradle-strict.sh` fails on), `--warn-uninitialized -Werror=dev` before. A CMake
developer warning anywhere in the configured tree (ggml's and the engines' upstream CMake included, which pass today)
fails the configure, and uninitialized variables are reported. CMake 4.5's `non-target-directive` warning (any
`add_compile_options()` / `include_directories()`, which ggml, GoogleTest and `kggml-common.cmake` use on purpose)
stays a warning. `scripts/tests/test-cmake-dev-checks.sh` (ci-local `cdc-test`) checks the choice per version.

The same file's `kggml_cmake_launchers` gives every host build script a compiler launcher, so local and cloud-session
builds use ccache as CI does: an explicit `CMAKE_C_COMPILER_LAUNCHER` / `CMAKE_CXX_COMPILER_LAUNCHER` in the
environment wins (also an empty one, or `sccache`); otherwise `ccache` when it is on `PATH` and `KGGML_CCACHE` is not
`0` (not on Windows hosts, where MSVC's `/Zi` debug information is not cacheable); otherwise none. The value is always
passed to CMake, so `KGGML_CCACHE=0` also takes effect in a tree configured with ccache. The script tests cover it too.

### Binary hardening (`KGGML_HARDENING`)

Every native build hardens every binary it produces, ggml and the upstream engines included (they are compiled into
the shipped libraries): `KGGML_HARDENING` in
[`kggml-runtime/native/cmake/kggml-common.cmake`](../kggml-runtime/native/cmake/kggml-common.cmake), on by default.
GCC / Clang: `-fstack-protector-strong`, `-D_FORTIFY_SOURCE=3` (2 on Apple and Android; optimised builds, never with
sanitizers), on Linux and Android `-z relro -z now -z noexecstack` and `-fcf-protection=full` (x86_64) /
`-mbranch-protection=standard` (arm64). MSVC: `/guard:cf`, plus `/CETCOMPAT` on x64. The windows-arm64 preset (clang
driver for the MSVC ABI, `lld-link`) keeps lld-link's ASLR / DEP defaults.

The audits check the binaries: [`scripts/ci/audit-hardening.sh`](../scripts/ci/audit-hardening.sh) (ELF: full RELRO,
BIND_NOW, non-executable stack, `__stack_chk_fail` import, and on Linux x86_64 the IBT + SHSTK note; Mach-O: stack
protector), run by `audit-host-linkage.sh`, `audit-android-linkage.sh` and the engines' linkage audits; and
`audit_pe_linkage.py hardening` (ASLR, high-entropy VA, DEP everywhere, `/guard:cf` + `/CETCOMPAT` on x86_64), run
in the Windows job and inside the windows-arm64 and GPU add-on audits. `scripts/tests/test-audit-hardening.sh`
(repo-hygiene `script-tests`, ci-local `hard-test`) builds throwaway libraries with each protection missing and proves
the ELF audit fails on every one. Measured cost on the Linux x86_64 host (ggml
CPU mat-mul, 2048x2048 weights x 32 columns, median of 6 alternating runs per build): F16 +0.8%, Q4_0 +3.4%, Q8_0
-2.5%, within the run-to-run noise of the measurement.

### glibc baseline of the Linux desktop natives

The `linux-x86_64` and `linux-aarch64` libraries in the JVM jars (`kggml-runtime`, `kggml-runtime-vulkan`, and the
engines' since #389) must load
on Ubuntu 22.04 / Debian 12 and newer (#329): glibc 2.35 and GCC 12's libstdc++ (`GLIBCXX_3.4.30`, `CXXABI_1.3.13`).
A library built on the runner's own image needs that image's glibc (0.2.0, built on `ubuntu-latest`, needed 2.43),
so [`scripts/ci/build-linux-baseline.sh`](../scripts/ci/build-linux-baseline.sh) builds them in a container from
[`scripts/ci/linux-baseline/Dockerfile`](../scripts/ci/linux-baseline/Dockerfile): Ubuntu 22.04 pinned by digest, GCC
12 (the same hardening flags as every other build), CMake from PyPI (22.04's is older than 3.24) and the glslc of the
LunarG Vulkan SDK that `setup/windows.ps1` pins (22.04 has no glslc package; the NDK's lacks cooperative matrix
support). The container runs as the calling user on the checkout, writes the usual `build/native-release-install`
and `build/native-vulkan-jvm`, and then
[`scripts/ci/audit-glibc-baseline.sh`](../scripts/ci/audit-glibc-baseline.sh) fails every library that references a
`GLIBC_` / `GLIBCXX_` / `CXXABI_` version above the baseline, naming the symbols. `desktop-natives.yml` builds the
release this way, the engines included (`--engines`, which builds whisper, llama and diffusion against the release
runtime into the same prefix); the Ubuntu job of `ci.yml` runs the same build (x86_64 with the engines and the Vulkan
add-on, then aarch64 without the engines) in the
full matrix (`ci_full`) and on `ci_release_dry_run` changes, the Dockerfile and both scripts included, as its last step; `ci-local.sh`
step `baseline` runs it under the same condition (Docker on a Linux x86_64 host, else `SKIPPED`).
`scripts/tests/test-audit-glibc-baseline.sh` (repo-hygiene `script-tests`, ci-local `glibc-test`) proves the audit
fails on each kind of version above a baseline. Locally: `./scripts/ci/build-linux-baseline.sh linux-x86_64 --vulkan --engines`
(Docker on an x86_64 Linux host).

### Kover coverage gate

The Linux job runs [`scripts/ci/coverage.sh`](../scripts/ci/coverage.sh) right after `./gradlew check` on **every** run
of the job (PRs included). Kover instruments the JVM test tasks `check` has just run, so the step only merges the
coverage data into `build/reports/kover` and costs seconds (measured for #148: 2 s after `check`, 75 s from cold on a 4-core host). It writes the line/branch totals to the
job summary, uploads `build/reports/kover/html` as the `coverage-report` artifact, and fails when either total is
below its floor in [`scripts/ci/coverage-floor.env`](../scripts/ci/coverage-floor.env). `KGGML_MIN_LINE_COVERAGE` /
`KGGML_MIN_BRANCH_COVERAGE` in the environment override the file (e.g. `KGGML_MIN_LINE_COVERAGE=99` proves the gate
fails). Locally: `./scripts/ci-local.sh --only coverage`, or `./scripts/ci/coverage.sh -Pkggml.requireNative=true`.

**Ratchet policy:** never lower a floor. When a PR raises a total by 1 point or more over its floor, set that floor to
the new measured value minus 1, rounded down, in the same PR. A PR that drops coverage below a floor adds tests
instead of lowering it.

Jobs outside the classifier's step flags:

| Job | Runs | What |
| --- | --- | --- |
| `sanitizers` (`ubuntu-latest`, 90 min) | Full matrix only (`ci_full`): `schedule` (nightly), `workflow_dispatch`, PRs labelled `ci:full` and release PRs; never on a regular PR | `scripts/ci/native-sanitizers.sh asan`, then `tsan`, then `fuzz` (separate steps, so one failure does not hide the others): the runtime + whisper + llama + diffusion CTest suites built with `KGGML_SANITIZE` (`*-asan` / `*-tsan` presets, `build/native*-asan` / `-tsan`), options from `scripts/ci/sanitizers/env.sh`, upstream-only suppressions in `scripts/ci/sanitizers/*.supp`; then the whisper PCM libFuzzer targets (`kggml-whisper/native/tests/fuzz`, 60 s each under ASan + UBSan, `build/native-whisper-fuzz`; runner setup `linux.sh --fuzz` adds Clang's libFuzzer runtime) and the llama targets (`kggml-llama/native/tests/fuzz`: `fuzz_llama_grammar` GBNF constraints, `fuzz_llama_state` KV-cache snapshot restore, `fuzz_llama_image` in-memory images handed to libmtmd; the real library on the generated tiny model and projector, built with `KGGML_LLAMA_FUZZ=ON` against a Clang ASan runtime in `build/native-fuzz` / `build/native-llama-fuzz`; their seed corpus is also replayed by the regular llama CTest suite on every PR). The llama targets run in libFuzzer fork mode: a timeout or out-of-memory input is an upstream llama.cpp resource limit (nested GBNF repetitions grow the grammar stacks exponentially), so it is saved, listed in the job summary and uploaded as `llama-fuzz-resource-limits` without failing the job; a crash, sanitizer report or violated invariant fails it. Crashing fuzz inputs are uploaded with the CTest logs. Last, `scripts/ci/native-coverage.sh` (#204): the runtime and engines built with Clang and `KGGML_COVERAGE=ON` (`-fprofile-instr-generate -fcoverage-mapping`, `build/native*-coverage`), their CTest suites, and an llvm-cov report of the first-party sources only (no `third_party/`, tests or build trees), uploaded as the `native-coverage` artifact with its totals in the job summary. Report-only: there is no native floor yet. Locally: `./scripts/ci-local.sh --only sanitizers` |

### Benchmarks (`benchmarks.yml`)

[`.github/workflows/benchmarks.yml`](../.github/workflows/benchmarks.yml) runs the performance regression suite
([`benchmarks/README.md`](../benchmarks/README.md), #288) through its only entry point,
[`scripts/ci/benchmark.py`](../scripts/ci/benchmark.py). It is a separate workflow, not a job of `ci.yml`: a slow or
noisy benchmark must never block a pull request, or `snapshot.yml`, which follows a green nightly `ci.yml`.

- **Triggers:** `schedule` (`43 8 * * *` UTC, after the 07:17 `ci.yml` nightly) on `main`; `workflow_dispatch` (input
  `set`: `ci` or `extended`); `pull_request` with `types: [labeled]`, where the job runs only for the label
  `ci:bench`. Because the trigger types include neither `opened` nor `synchronize`,
  [`scripts/ci/pr_workflows.py`](../scripts/ci/pr_workflows.py) never counts the workflow as required and
  `wait-pr-checks.sh` never waits for it (`scripts/tests/test_pr_workflows.py`). `permissions: {}` at the top;
  concurrency `benchmarks-<ref>-<label>`, cancelled in progress only for pull requests (the label is in the group, so
  adding another label never cancels a running benchmark).
- **Job `bench`** (`ubuntu-latest` and `macos-latest`, CPU only, 60 min, `contents: read`): runner setup
  (`scripts/ci/setup/linux.sh --bench` installs GNU `time`), Release host builds of the runtime and the three engines
  (`build-host.sh --no-tests`), the models from `actions/cache` (`~/.cache/kggml/bench-models`, key
  `bench-models-<hash of benchmarks/models.json>`), `benchmark.py fetch-models` and `benchmark.py run`, the
  `report.json` artifact `benchmark-<os>` (90 days), and `benchmark.py summary` into the job summary: every metric
  against the latest `benchmark-data` records of the same host fingerprint, plus a "vs last release" column. Metal is
  not benchmarked (the paravirtual device is not representative and can hang, #236), nor is Windows (the Linux CPU
  path on the slowest runners); both have manual procedures.
- **Job `record`** (only on `schedule` on `main`; `contents: write`; concurrency group `benchmark-data`, never
  cancelled): downloads the reports, files each with `benchmark.py record` as
  `results/<fingerprint>/<yyyy-mm-dd>-<sha12>.json` on the orphan branch **`benchmark-data`** (created with a
  `README.md` by the first run; no ruleset covers it), pushes (one retry with a rebase on a conflict), then runs
  `benchmark.py compare` against that history and fails on a regression: the red nightly is the notification.
  Artifacts expire after 90 days, while a regression baseline and a "since last release" comparison need a longer
  history; one small JSON per OS per night stays far below the 1 MiB blob limit of `audit-history.sh`.
- **Regression rules** (`compare`): the baseline is the median of the last 7 nightly records with the same fingerprint
  (SHA-256 of OS, architecture, CPU model, logical cores and memory, 12 hex digits; hosted runner hardware varies) and
  the same `kggmlVersion` major.minor line, with at least 3 records (otherwise "no baseline", pass). Thresholds on the
  median in the bad direction: 15 % for `*PerSecond`, `*Ms` and `realTimeFactor`, 30 % for `loadMs`, 10 % for
  `peakRssMb`. A metric with a coefficient of variation above 0.10 is `noisy` and not judged. The job fails only when
  the same metric of the same scenario regressed in the two most recent records of a fingerprint.
- **Pull requests (`ci:bench`)** are report-only: the summary compares with the latest records and never fails. Create
  the label once with `gh label create ci:bench --description "Run the benchmark workflow on this PR (report-only)"`.
- **Locally:** `./scripts/ci-local.sh --only bench` (opt-in, never part of the default or `--full` run: a 1.7 GB
  download and a long run), or the `benchmark.py` commands of `benchmarks/README.md`.

---

### Native size report

[`scripts/ci/native-size-report.sh`](../scripts/ci/native-size-report.sh) (#450) strips every native library the
checkout has built the way an app build does (`llvm-strip --strip-unneeded`; `--strip-debug` for the Apple archives),
prints one table per platform and fails when a library is more than 5 % over its budget in
[`scripts/ci/native-size-budget.txt`](../scripts/ci/native-size-budget.txt) (`<platform> <library> <KiB>`), or when a
shipped library on a budgeted platform has no budget. A budgeted library a scoped build skipped is reported as
`not built`; one more than 5 % below its budget gets a note to lower it. A deliberate increase runs
`./scripts/ci/native-size-report.sh --update` and commits the new budget in the same pull request, saying why in the
description. [`scripts/ci/build-android-natives.sh`](../scripts/ci/build-android-natives.sh) runs it last for the
Android ABIs (the Ubuntu job and `./scripts/ci-local.sh` step `android`), so a change to the report or the budget file
sets `ci_native`. Desktop release libraries (`build/native-release-install`) and Apple archives (`build/native-apple`)
are measured when present; platforms without budget lines are only reported. The Android budgets are measured with the NDK CI and
`release.yml` use (the runner's newest, `ANDROID_NDK_LATEST_HOME`); a local build with another NDK can land outside
them, so update budgets with that NDK in `ANDROID_NDK_HOME`, and expect a runner image's NDK update to move them. `--markdown` prints the README's
"Binary size" table. Its test is [`scripts/tests/test-native-size-report.sh`](../scripts/tests/test-native-size-report.sh).

## 4. Repo-Hygiene Audit Classification (`repo-hygiene.yml`)

Hygiene rules are additive: a single file can trigger multiple audits (for example, `kggml-runtime/src/commonMain/.../*.kt`
triggers Linux + macOS in `ci.yml` plus `docs-audit` for public KDoc; `NOTICE` triggers `license-audit` and `docs-audit`).

| Job | Triggered By |
| --- | --- |
| `agent-parity` | `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.agents/**`, `.antigravity/**`, `.claude/**`, `.codex/**`, `.gemini/**`, `scripts/verify-agent-parity.sh`, `scripts/sync-agent-mirrors.sh`, `scripts/ci/python.sh`, `.github/workflows/repo-hygiene.yml` |
| `workflow-audit` | `.github/{workflows,actions}/**.y(a)ml`, `.github/{actionlint,zizmor,dependabot}.y(a)ml`, `.shellcheckrc`, `scripts/ci/{verify-hosted-runners,lint-workflows,lint-shell}.sh`, `scripts/ci/requirements-{workflow,shell}-lint.txt`, `scripts/ci/setup/{workflow-lint-venv,linux}.sh`, `scripts/tests/test-{verify-hosted-runners,lint-workflows}.sh`, `scripts/ci/{sast_coverage,pr_workflows}.py`, `scripts/tests/test_sast_coverage.py`. Runs [`scripts/ci/verify-hosted-runners.sh`](../scripts/ci/verify-hosted-runners.sh), [`scripts/ci/lint-workflows.sh`](../scripts/ci/lint-workflows.sh), `scripts/ci/sast_coverage.py audit` (see [Security scanning](#security-scanning-codeql-dependency-review-osv-scorecard)) and their tests |
| `license-audit` | `LICENSE`, `NOTICE`, `.gitmodules`, `kggml-*/native/third_party/**`, `CMakeLists.txt`, `*.cmake`, binary/model/audio/image/archive extensions, any git-detected binary file, any deleted/renamed file (guards `NOTICE` fixture paths), `scripts/ci/verify-licenses.sh`, `scripts/tests/test-verify-licenses.sh`, `benchmarks/models.json` (every benchmark model needs a commit-pinned URL, an allowed license and a `NOTICE` row), `.github/workflows/repo-hygiene.yml`, or any unclassified file |
| `docs-audit` | `*.md`, `NOTICE`, `docs-snippets/**`, `kggml-bom/build.gradle.kts`, `gradle.properties`, `gradle/libs.versions.toml` (README Kotlin / API versions), library main Kotlin sources (`kggml-*/src/*Main/**/*.kt`, for KDoc), any deleted/renamed file (guards Markdown relative links), `scripts/ci/verify-docs.sh`, `scripts/ci/verify_docs.py`, `scripts/tests/test-verify-docs.sh`, `.github/workflows/repo-hygiene.yml`, or any unclassified file |
| `format-audit` | First-party C/C++/Objective-C++ sources (`kggml-*/native/{src,jni,include,tests,shared}/**/*.{c,cc,cpp,h,hpp,m,mm}`; never `third_party/`), `.clang-format`, `scripts/ci/check-clang-format.sh`, `scripts/tests/test-check-clang-format.sh`; first-party CMake files (`CMakeLists.txt`, `*.cmake`, `*.cmake.in` outside `third_party/`), `.gersemirc`, `scripts/ci/check-cmake-format.sh`, `scripts/ci/requirements-cmake-format.txt`, `scripts/ci/setup/cmake-format-venv.sh`, `scripts/tests/test-check-cmake-format.sh`; `scripts/ci/setup/{linux,macos}.sh` (install the pinned tools), `.github/workflows/repo-hygiene.yml`, or any unclassified file |
| `shell-lint` | Any tracked `*.sh` outside `third_party/`, `.githooks/**`, `.shellcheckrc`, `scripts/ci/requirements-shell-lint.txt` (the pinned ShellCheck + shfmt), `.github/workflows/repo-hygiene.yml`, or any unclassified file. Runs [`scripts/ci/lint-shell.sh`](../scripts/ci/lint-shell.sh) and its test |
| `python-lint` | Any tracked `*.py` outside `third_party/`, `ruff.toml`, `mypy.ini`, `scripts/ci/{lint-python.sh,requirements-python-lint.txt,setup/python-lint-venv.sh}`, `scripts/tests/test-lint-python.sh`, `.github/workflows/repo-hygiene.yml`, or any unclassified file. Runs [`scripts/ci/lint-python.sh`](../scripts/ci/lint-python.sh) and its test |
| `script-tests` | Only the unit test(s) under `scripts/tests/` whose subject script or test file changed (`wait-pr-checks` (+ `pr_workflows` and `auto-approve-pr`; also on `classify_changes.py` and any workflow edit, since its test reads every workflow's trigger), `verify_release` (+ `release_versions`, `release_notes` and its template, `upload-central-bundle`), `check_native_arch`, `audit_pe_linkage`, `check-jni-critical`, `native-werror` (`kggml-common.cmake`), `osv_scan`, `audit-history`, `audit-binary-symbols`, `check-c-abi`, `gradle-strict`, `sync-session-checkout`, `audit-apple-single-ggml`, `publish-snapshot` (also on `snapshot.yml` / `post-release.yml` edits), `api-docs` (+ `dokka-versioning.init.gradle`; also on `api-docs.yml` edits), `samples-at-tag`, `report-nightly-failure` (+ `codeql-kotlin-diagnose`), `native-size-report` (+ `native_size_report.py`, the budget file), `benchmark` (`scripts/ci/benchmark.py`, `test-benchmark.sh`, `test_benchmark.py`, `benchmarks/models.json`), `classify_changes`), plus `test-classify-changes.sh` on `.github/workflows/ci.yml` edits and all tests on `.github/workflows/repo-hygiene.yml` edits |
| `secret-scan` | Every ready PR (runs in parallel with `classify`) and `workflow_dispatch` |
| `changelog` | Every ready PR (runs in parallel with `classify`) and `workflow_dispatch` (structure only). Validates `CHANGELOG.md`, `changelog.d/` and `docs/KNOWN_LIMITATIONS.md`, requires a fragment for a change to a published module's main sources, native code (not tests, build scripts or submodule pins), API dumps or build file, and an `### Upgrading` entry for a removed API dump line; the `no-changelog` label (read at run time) or a `Changelog: none` commit trailer waives that ([`docs/RELEASING.md`](RELEASING.md#release-notes)). `./scripts/ci-local.sh` runs it on every invocation |
| `wrapper-validation` | Every ready PR (runs in parallel with `classify`, independent of the diff) and `workflow_dispatch`. [`gradle/actions/wrapper-validation`](https://github.com/gradle/actions/tree/main/wrapper-validation) checks every committed `gradle-wrapper.jar` (the root build's and both samples', `min-wrapper-count: 3`) against the checksums of the official Gradle releases, which is also what OpenSSF Scorecard's Binary-Artifacts check looks for; [`scripts/ci/verify-gradle-wrappers.sh`](../scripts/ci/verify-gradle-wrappers.sh) then checks each wrapper's pinned `distributionSha256Sum` and jar against Gradle's published checksums and that the three wrappers agree (#263). The steps live in the reusable [`gradle-wrapper-validation.yml`](../.github/workflows/gradle-wrapper-validation.yml), which also runs on every push to `main` so Scorecard sees a successful run on `main`'s latest commit (#355). `./scripts/ci-local.sh` runs it (steps `wrappers`, `wr-test`) on every invocation |

---

### Shell lint (ShellCheck + shfmt)

The `shell-lint` job of `repo-hygiene.yml` runs [`scripts/ci/lint-shell.sh`](../scripts/ci/lint-shell.sh) on every
first-party shell script: tracked `*.sh` files and the git hooks in `.githooks/`, never `third_party/`. ShellCheck runs
at severity `style` with the root [`.shellcheckrc`](../.shellcheckrc) (sourced files are followed relative to the
sourcing script) and shfmt checks the formatting (`-i 2 -ci -bn`: 2-space indent, indented `case` arms, `&&` / `||` /
`|` at the start of a continued line). There is no baseline: fix a finding, or add `# shellcheck disable=SCxxxx # <why>`
in front of the command when it is a false positive. ShellCheck and shfmt are pinned as PyPI wheels in
[`scripts/ci/requirements-shell-lint.txt`](../scripts/ci/requirements-shell-lint.txt) (Dependabot `pip` bumps them);
`scripts/ci/setup/linux.sh --shell-lint` (or `macos.sh --shell-lint`) installs them into `~/.cache/kggml/shell-lint`,
and the gate rejects any other version. Locally: `./scripts/ci-local.sh --only parity` (reported as `SKIPPED` without
the pinned tools); reformat with `./scripts/ci/lint-shell.sh --fix`. The one-time reformat commit is listed in
[`.git-blame-ignore-revs`](../.git-blame-ignore-revs).

### Workflow lint (actionlint + zizmor)

The `workflow-audit` job of `repo-hygiene.yml` also runs [`scripts/ci/lint-workflows.sh`](../scripts/ci/lint-workflows.sh):
actionlint on every tracked workflow under `.github/workflows/`, zizmor on those workflows, the composite
actions under `.github/actions/` and `.github/dependabot.yml`.

- **actionlint** checks workflow syntax, `${{ }}` expressions, `needs` / `steps` references, runner labels and the
  inputs of known actions, and runs the pinned ShellCheck of the shell lint on every `bash` / `sh` `run:` block (not
  on `cmd` or `pwsh` steps, which actionlint does not shell-check). Settings:
  [`.github/actionlint.yaml`](../.github/actionlint.yaml) (each ignore says why and when to drop it).
- **zizmor** audits workflow security offline (no GitHub API, so the result does not depend on a token): template
  injection of `${{ }}` into scripts (pass values through `env:` instead), checkouts that persist credentials
  (`persist-credentials: false` unless a later step pushes), actions not pinned by commit SHA, App tokens without
  `permission-*` inputs, dangerous triggers (`pull_request_target`, `issue_comment`, `workflow_run`), cache poisoning
  of release builds (`release.yml` and `snapshot.yml` run `setup-gradle` with `cache-disabled: true`), and Dependabot
  updates without a cooldown. Settings: [`.github/zizmor.yml`](../.github/zizmor.yml).

Every action is pinned by its full commit SHA with the release as a comment (`uses: actions/checkout@<sha> # v7.0.1`);
Dependabot (`github-actions`) updates the SHA and the comment together. There is no baseline: fix a finding, or add a
reasoned `# shellcheck disable=SCxxxx # <why>` before the command in a `run:` block or `# zizmor: ignore[<audit>] <why>`
on the line zizmor reports when the finding cannot apply. actionlint and zizmor are pinned as PyPI wheels in
[`scripts/ci/requirements-workflow-lint.txt`](../scripts/ci/requirements-workflow-lint.txt) (Dependabot `pip` bumps
them); `scripts/ci/setup/linux.sh --workflow-lint` (or `macos.sh --workflow-lint`) installs them into
`~/.cache/kggml/workflow-lint` and the pinned ShellCheck into the shell lint's `~/.cache/kggml/shell-lint`, and the gate
rejects any other version. Locally:
`./scripts/ci-local.sh --only parity` (step `wf-lint`, reported as `SKIPPED` without the pinned tools).

### CMake format (gersemi)

The `format-audit` job of `repo-hygiene.yml` also runs [`scripts/ci/check-cmake-format.sh`](../scripts/ci/check-cmake-format.sh)
on every first-party CMake file (tracked `CMakeLists.txt`, `*.cmake` and `*.cmake.in`, never `third_party/`) against
the root [`.gersemirc`](../.gersemirc) (4-space indent, 120 columns). gersemi is pinned in
[`scripts/ci/requirements-cmake-format.txt`](../scripts/ci/requirements-cmake-format.txt) (Dependabot `pip` bumps it);
`scripts/ci/setup/linux.sh --cmake-format` (or `macos.sh --cmake-format`) installs it into
`~/.cache/kggml/cmake-format`, and the check rejects any other version. Locally: `./scripts/ci-local.sh --only parity`
(step `cmake-fmt`, `SKIPPED` without the pinned tool); `./scripts/ci/check-cmake-format.sh --fix` reformats (with
gersemi's `--safe`, which verifies that the reformatted code parses to the same commands). The one-time reformat
commit is listed in [`.git-blame-ignore-revs`](../.git-blame-ignore-revs).

### Python lint (Ruff + mypy)

The `python-lint` job of `repo-hygiene.yml` runs [`scripts/ci/lint-python.sh`](../scripts/ci/lint-python.sh) on every
first-party Python script (tracked `*.py` files, today the CI and release tooling in `scripts/ci/`; never
`third_party/`):

- **Ruff** lints with the rule sets of the root [`ruff.toml`](../ruff.toml) (pycodestyle, Pyflakes, isort, bugbear,
  pyupgrade, simplify, Pylint; the Pylint size and magic-value heuristics are off, each with its reason) and checks the
  formatting (Ruff's Black-style formatter, 120 columns). The scripts target Python 3.11 (`tomllib`), except
  `audit_pe_linkage.py` and `check_native_arch.py`, whose test wrappers accept 3.9 (`per-file-target-version`).
- **mypy** type-checks every script with the root [`mypy.ini`](../mypy.ini): non-strict, but the bodies of unannotated
  functions are checked too (`check_untyped_defs`), so a `None` result used as a match, or a JSON value indexed as the
  wrong type, fails before it can break a release or skip CI.

There is no baseline: fix a finding, or add a reasoned `# noqa: <code>  # <why>` (Ruff) or
`# type: ignore[<code>]  # <why>` (mypy) when it cannot apply. Ruff and mypy are pinned in
[`scripts/ci/requirements-python-lint.txt`](../scripts/ci/requirements-python-lint.txt) (Dependabot `pip` bumps them);
`scripts/ci/setup/linux.sh --python-lint` (or `macos.sh --python-lint`) installs them into
`~/.cache/kggml/python-lint`, and the gate rejects any other version. Locally: `./scripts/ci-local.sh --only parity`
(step `py-lint`, reported as `SKIPPED` without the pinned tools); `./scripts/ci/lint-python.sh --fix` applies Ruff's
safe fixes and reformats. The one-time reformat commit is listed in [`.git-blame-ignore-revs`](../.git-blame-ignore-revs).

## 5. Verifying Locally

`./scripts/ci-local.sh` uses the same classifier to choose its steps: it classifies every file that differs from the
merge base with `origin/main` (commits plus staged, unstaged and untracked changes) and runs a step or hygiene sub-check
only when the matching `ci.yml` / `repo-hygiene.yml` job or step would run (`--full` or `--only` runs everything named;
no `origin/main` runs everything). One difference: an edit to `ci.yml` confined to its trigger settings (`workflow-ci-triggers`) is
treated as a full `ci.yml` change, so locally it runs more than CI. `./scripts/ci-local.sh --plan` prints the classification and
the steps it would run.

```bash
# Inspect what workflows, platforms, step flags, and native cache key your branch changes would run
python3 scripts/ci/classify_changes.py --base origin/main --head HEAD --json

# Audit every tracked file and verify 100% parity with ci.yml paths
python3 scripts/ci/classify_changes.py --verify-repo

# Run the full classifier test suite
./scripts/tests/test-classify-changes.sh
```

### Gradle configuration cache

The root build, `samples/kggml-showcase` and `samples/whisper-only-minimal` enable Gradle's configuration cache in their `gradle.properties` (`org.gradle.configuration-cache=true`, issue #147). Each Gradle invocation reuses a stored task graph when the requested tasks, `-P` / `-D` properties, the environment variables and files read at configuration time, and the build scripts are unchanged (it prints `Reusing configuration cache.`), and re-configures otherwise. CI runners start without stored entries (`gradle/actions/setup-gradle` does not persist them without an encryption key), so CI only gains on repeated invocations within one job.

To debug a configuration-cache failure:

```bash
# Report every problem instead of failing on the first; the report lists each one with its task and script line
./gradlew <tasks> --configuration-cache-problems=warn
#   -> build/reports/configuration-cache/<hash>/<hash>/configuration-cache-report.html
# Rule out the cache itself for one run
./gradlew <tasks> --no-configuration-cache
```

The usual cause is a task action (`doFirst` / `doLast` / `onlyIf`) that reads a script-level `val`, calls a script function or uses `project`: that serializes the build script object ("cannot serialize Gradle script object references"). Copy the value into a task-local `val` in the task's configuration block (or a task input) and use that in the action. Read external values with `providers.gradleProperty` / `providers.systemProperty` / `providers.environmentVariable`. Only a third-party task that cannot be fixed may use `notCompatibleWithConfigurationCache("<reason + upstream issue link>")`.

### Failed tests and the build cache

When `allTests` is part of a build (`check` runs it), the Kotlin Multiplatform plugin by default sets `ignoreFailures` on every test task and lets only `allTests` fail, so that it can write one merged report. For Gradle the failed test task then succeeded, and its result goes into the build cache. The plugin remembers failed tasks only in the module's `build/test-results/kotlin-test-tasks-state.bin`: without that file (another machine, a CI runner that restored `main`'s Gradle home, a deleted build directory) the failed result came back `FROM-CACHE` and the build passed (issue #571).

The root build and both sample builds therefore set `kotlin.tests.individualTaskReports=true` in their `gradle.properties`: a test task with a failed test fails by itself, and Gradle never stores or reuses a failed task. Passing tests are cached as before. `allTests` still writes the merged report when every test passed; after a failure, read the report of the failed task (`<module>/build/reports/tests/<task>/index.html`). [`scripts/tests/test-failed-tests-not-cached.sh`](../scripts/tests/test-failed-tests-not-cached.sh) tests both with a test added to `:kggml-core-api` from a temporary directory (the Ubuntu job and `./scripts/ci-local.sh` step `check`). Entries cached before the property was set stay in a local cache until the tests' inputs change: delete `~/.gradle/caches/build-cache-1` once to drop them.

### Dependency resolution retries

Gradle retries a dependency or plugin download that fails with a transient error (HTTP 429, 408 or 5xx, a socket error) only three times, about three seconds in all, so a short Maven Central or Gradle Plugin Portal outage failed whole jobs: the nightly of issue #381 failed in its first Gradle step because `org.jetbrains.dokka` could not be resolved, while macOS and Windows resolved the same version. The root build and both sample builds therefore set `systemProp.org.gradle.internal.repository.max.tentatives=6` in their `gradle.properties`: six tries with doubling backoff (1 s, 2 s, 4 s, 8 s, 16 s), about half a minute before a failure is reported. A permanent failure (401, 403, 404, a missing version) is not retried and fails as before. The property is internal to Gradle: after a Gradle update, check that it is still read (`org.gradle.internal.repository.max.tentatives` in the distribution's `lib/plugins/gradle-dependency-management-*.jar`) and that a repository answering 503 is asked six times.

### JDK setup

Every job that runs Gradle sets up JDK 17 with the composite action
[`.github/actions/setup-jdk`](../.github/actions/setup-jdk/action.yml), never with `actions/setup-java` directly. It
takes the Temurin JDK bundled with the Ubuntu and Windows runner images, which downloads nothing. On macOS, or when
that fails, it downloads Azul Zulu, then Amazon Corretto, then the Microsoft Build of OpenJDK, each only if the one
before failed. A vendor that failed and was replaced leaves an error annotation in the run without failing the job.
Temurin is not downloaded: Adoptium took its API offline on 2026-12-24 during a security investigation. The action
is part of the checkout, so the job checks out the repository first.

### Maven Central mirrors

Retries do not help when Maven Central keeps answering HTTP 429: it rate-limits by IP, and GitHub-hosted runners share their egress IPs with every other repository's jobs (a release dry run failed in its `linux-x86_64` desktop job with 429s on plugin downloads despite the retries above). Every CI job that runs Gradle therefore reads Maven Central through Google's public mirror (`maven-central.storage-download.googleapis.com`, no account, separate rate limits), the same Gradle init script that cloud agent sessions use (`scripts/gradle/maven-central-mirror.init.gradle.kts`):

- `scripts/ci/setup/linux.sh`, `macos.sh` and `windows.ps1` install it into the Gradle user home's `init.d/` when `GITHUB_ACTIONS=true` (through `scripts/install-gradle-mirror.sh` on Linux and macOS), before any of their early exits, so it applies to every Gradle build of the job: the root build, both sample builds and Gradle runs inside scripts. `codeql.yml`, which runs no setup script, calls `scripts/install-gradle-mirror.sh` itself; so must any new job that runs Gradle without a setup script.
- Every `mavenCentral()` repository is pointed at the mirror, which is also put ahead of the Gradle Plugin Portal (the Portal redirects Kotlin and other artifacts to Maven Central). Maven Central itself stays last as a fallback, for an artifact the mirror does not have yet (a release minutes old). Google Maven and the Plugin Portal are read as before.
- The mirror serves Maven Central's files unchanged, with their checksum files, so the resolved artifacts are the same.
- CI sets no `KGGML_GRADLE_MIRROR_URL`, so the self-hosted mirror of cloud sessions is not used there. Contributors' machines resolve from Maven Central directly; `KGGML_GRADLE_MIRROR=1` installs the mirror there too, `KGGML_GRADLE_MIRROR=0` skips it on a runner.

### Gradle deprecation gate

Every Gradle call in `ci.yml` and `./scripts/ci-local.sh` (root build and both sample builds, plus `scripts/ci/coverage.sh` and `scripts/ci/stage-release.sh`) runs through `scripts/ci/gradle-strict.sh <gradle args>` (issue #152). It runs `./gradlew` of the current directory with `--warning-mode all` and fails the step when the log has a deprecation warning that `scripts/ci/gradle-deprecations-allowlist.txt` does not list, even if Gradle itself succeeded. That is `--warning-mode=fail` minus the deprecations raised inside third-party plugins we cannot change (Kover, the Kotlin Gradle Plugin, Compose Hot Reload); those stay visible in the log, and each allowlist entry names the release that fixes it. Kotlin compiler deprecation warnings in `*.gradle.kts` scripts and `build-logic/` count too: Gradle 9 reports an eager `tasks.create` only that way. Native toolchain output relayed by the engines' CMake tasks does not count (clang / GCC / MSVC diagnostics such as `json.hpp:24314:35: warning: ... is deprecated [-Wdeprecated-literal-operator]` from a bundled third-party header, the source excerpts they print, and linker warnings): it is not a Gradle deprecation. Local `./gradlew` builds stay lenient (`gradle.properties` sets no `org.gradle.warning.mode`).

When the gate fails:

```bash
# See where the deprecated API is called
./gradlew <tasks> --warning-mode all --stacktrace
# One-off run that reports unlisted deprecations without failing
KGGML_GRADLE_DEPRECATIONS=warn ./scripts/ci/gradle-strict.sh <tasks>
```

Fix our own call sites (`build-logic/`, build scripts). Add an allowlist entry (an extended regular expression anchored on the message, with the plugin, the Gradle release that removes the API and the fixing plugin release in a comment) only for a deprecation that comes from a third-party plugin; remove it with the dependency update that fixes it. `scripts/tests/test-gradle-strict.sh` tests the gate.
