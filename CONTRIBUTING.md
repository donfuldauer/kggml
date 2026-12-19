# Contributing to Kggml

Thanks for your interest in Kggml. Bug reports, documentation fixes and code changes are all welcome. This guide
explains how to set up the project, the rules the code follows, and how pull requests are checked.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Please report security problems
privately, as described in [SECURITY.md](SECURITY.md), not in public issues.

## Ways to contribute

- **Report a bug** with the [bug report form](https://github.com/donfuldauer/kggml/issues/new?template=bug-report.md).
  Include the platform, the engine, the `BackendConfig` and the model you used.
- **Suggest a feature** with the
  [feature request form](https://github.com/donfuldauer/kggml/issues/new?template=feature-request.md).
- **Send a pull request.** For anything bigger than a small fix, open an issue first so the design can be agreed
  before you write the code. Issues whose status is **Todo** are ready to be worked on once every issue blocking them (GitHub issue dependencies) is closed; **Backlog** issues are planned but not scheduled yet.
  Issues labelled `human-action` need only the owner (settings, accounts, decisions) and agents never pick them up.

## Setting up

Prerequisites:

- JDK 17
- CMake 3.24+ and a C++17 compiler (Clang, GCC or MSVC)
- Python 3.9+ (3.11+ for the agent-mirror scripts) and Bash, for the scripts in `scripts/`
- Optional: the Android SDK and NDK for Android builds; macOS with Xcode for iOS builds

```bash
git clone --recurse-submodules https://github.com/donfuldauer/kggml.git
cd kggml
./scripts/install-git-hooks.sh   # enables the commit-msg hook in .githooks/
./scripts/ci-local.sh            # builds and tests what your change touches
```

The [README](README.md#building-from-source) and each module's `native/README.md` describe the native builds for
every platform.

## Project layout

| Directory | Contents |
| --- | --- |
| `kggml-core-api/` | Public API types shared by every engine. Pure Kotlin, no native code. |
| `kggml-runtime/` | The one shared ggml build (CPU, plus Metal on Apple platforms) and its JNI / cinterop bindings |
| `kggml-runtime-vulkan/`, `kggml-runtime-opencl/` | Optional GPU add-ons: ggml's Vulkan (Android, desktop Linux) and OpenCL (Android) backends as modules the runtime loads |
| `kggml-whisper/`, `kggml-llama/`, `kggml-diffusion/` | One engine each: the upstream library as a git submodule, a C wrapper in `native/`, Kotlin bindings in `src/` |
| `kggml-upscaler/` | Optional ESRGAN image upscaler built from the diffusion engine's stable-diffusion.cpp submodule, without a diffusion model |
| `kggml-transcribe/` | Optional speech-to-text engine (Moonshine streaming) built on transcribe.cpp and the shared ggml |
| `kggml-model-manager/` | Optional pure-Kotlin downloads, model inspection and caching |
| `kggml-audio/` | Optional pure-Kotlin microphone capture (`Flow<FloatArray>` for Whisper streaming) |
| `kggml-bom/` | The BOM that aligns all published versions |
| `docs-snippets/` | The README code examples, compiled against the published artifacts |
| `integration-tests/` | Tests that load several engines into one process |
| `samples/` | The showcase app and the Whisper-only sample |
| `scripts/` | Local CI (`ci-local.sh`) and the checks it shares with GitHub Actions (`scripts/ci/`) |

## Rules for code

[AGENTS.md](AGENTS.md) is the full architecture reference. The rules that matter most:

- **Packages.** Everything lives under `com.donfuldauer.kggml` (`.core`, `.runtime`, `.whisper`, `.llama`,
  `.diffusion`, `.models`). Library modules use Kotlin explicit API mode.
- **One ggml.** Only `kggml-runtime` builds ggml. Engine libraries link to it dynamically and must not contain
  `ggml_*` symbols of their own. CI checks this.
- **Opt-in native features.** A feature that brings about 250 KB or more of stripped native code or data per ABI (or
  5 % of its host library), a third-party native dependency, a platform permission, or that is used without its host
  engine gets its own published add-on module; its engine builds and runs without it, and using the feature without
  the add-on throws an `InferenceException` naming the coordinate to add. A native library that grows past its budget
  in `scripts/ci/native-size-budget.txt` fails CI: update the budget in the same pull request and say why. See
  [docs/MODULES.md](docs/MODULES.md).
- **No singletons.** Engines are `AutoCloseable` classes. Each instance serializes `init`, inference and `close`
  on its own single-threaded dispatcher, and every inference call registers a native abort callback tied to the
  calling coroutine's job.
- **Safe native boundaries.** Every C/C++ entry point is `extern "C"`, catches all exceptions and returns an error
  code; Kotlin maps the code to an `InferenceException` subclass. Pass arrays without Kotlin-side copies
  (`usePinned` on Kotlin/Native; on JNI a native copy or direct buffer for inference input, and a
  `GetPrimitiveArrayCritical` pin only around short, bounded work, since it blocks the Android GC). Never write
  temporary audio or image files.
- **Formatting and lint.** ktlint (through Spotless, rules in [.editorconfig](.editorconfig)) formats every Kotlin
  file and Gradle script; run `./gradlew spotlessApply` before committing. Detekt
  ([config/detekt/detekt.yml](config/detekt/detekt.yml)) must report no new findings; each module's
  `detekt-baseline.xml` only lists findings that predate the check. `./scripts/ci/lint.sh` runs both.
- **No Kotlin warnings.** CI compiles every module with `-Pkggml.werror=true` (warnings are errors); run
  `./gradlew check -Pkggml.werror=true` locally, or `./scripts/ci-local.sh`, which passes it. Fix a warning rather
  than suppressing it; a `@Suppress("...")` needs a comment saying why the warning can't be fixed.
- **Public API needs KDoc.** Every public class, function and property needs a `/** */` comment, or an `@property`
  / `@param` line in its class's KDoc.
- **New API starts experimental.** See [Experimental API](#experimental-api).

### Experimental API

New public API is marked `@ExperimentalKggmlApi` unless the pull request says why it is stable
([README, "Versioning and API stability"](README.md#versioning-and-api-stability)). Give each marked declaration a KDoc
sentence starting "Experimental:" with the reason. The library modules opt in module-wide, so never write
`@OptIn(ExperimentalKggmlApi::class)` in library code; samples and README snippets opt in at the narrowest scope.

The compiler warns a caller about any call whose signature names an experimental class, even through a defaulted
parameter it does not pass, and cannot gate a value parameter. So an experimental option on a released options
class (`GenerationOptions`, `LlamaEngineOptions`, `LlamaContextConfig`, `WhisperOptions`,
`DiffusionGenerationParams`, ...) follows one pattern that keeps existing call sites warning-free:

- **A scalar or enum option** is a new defaulted constructor property annotated `@property:ExperimentalKggmlApi`,
  e.g. `@property:ExperimentalKggmlApi val contextShift: Boolean = false`. Reading it needs the opt-in; passing it to
  the constructor or to `copy` cannot be checked, so its KDoc says that doing so uses experimental API. An
  experimental enum type marks its entries (or the property), never the enum class.
- **An option object** is a class whose constructors and properties are annotated, never the class itself:
  `public class SamplerOptions @ExperimentalKggmlApi constructor(@property:ExperimentalKggmlApi val ...)`. The stable
  class holds it as `@property:ExperimentalKggmlApi val sampler: SamplerOptions? = null`.
- **Standalone API** (a new engine method, a class not stored in a stable class) annotates the declaration or class.

An override of an experimental member, and a public declaration whose parameter, receiver or return type names an
experimental class, is marked too. `ExperimentalApiTest` in `:architecture-tests` checks these rules, because the
module-wide opt-in turns off the compiler's own check for overrides.

## Tests

Every change ships with tests:

| Code | Tests |
| --- | --- |
| Pure Kotlin | `commonTest` with deterministic fakes (`./gradlew :<module>:allTests`) |
| C/C++ | CTest / GoogleTest suites in `native/tests`, run by each `build-host.sh` |
| Bindings | `jvmTest`, `androidUnitTest`, `iosSimulatorArm64Test` and `macosArm64Test` against the real native libraries |
| Samples and UI | Compose UI tests and the binary symbol audit of `samples/whisper-only-minimal` |

Test fixtures must be small, synthetic or MIT / CC0 licensed, and recorded in [NOTICE](NOTICE). Never commit model
weights. Checks that need a real device or a person (for example listening to audio) are written down in the
module's README and listed in [`docs/MANUAL_VERIFICATION.md`](docs/MANUAL_VERIFICATION.md).

## Documentation

- Every Kotlin block in `README.md` is a region of a file in `docs-snippets/`, marked with
  `// snippet:start <name>` and `// snippet:end <name>`, and the README marks the block with
  `<!-- snippet: <name> -->`. Change both together; `./gradlew :docs-snippets:build` compiles the snippets against
  the published artifacts.
- `./scripts/ci/verify-docs.sh` checks Markdown links and anchors, the README snippets, the Maven coordinates and the
  KDoc coverage of the public API. Add `--online` to also check external links. After changing `kotlin` or
  `android-minSdk` in `gradle/libs.versions.toml`, run it with `--fix` to update the README's badges and "Minimum
  Kotlin version" section to match.

## Changelog

[`CHANGELOG.md`](CHANGELOG.md) lists every release and is the source of its GitHub release notes. Do not edit it in
a feature pull request: a change that users of the SDK can notice adds a fragment, `changelog.d/<branch-or-issue>.md`,
with bullets under `### New APIs`, `### Fixes`, `### Security`, `### Performance`, `### Platforms & distribution`,
`### Upgrading` or `### Internal`, each naming its issue:

```markdown
### Fixes

- **Allocation failures are errors, not crashes** (#274): a GPU buffer that cannot be allocated now fails the model
  load with a typed `InferenceException` instead of aborting the process.
```

A removed or changed public API, default or behaviour also needs an `### Upgrading` bullet saying what users change.
The release pull request folds the fragments into `CHANGELOG.md`. Details: [`changelog.d/README.md`](changelog.d/README.md)
and [`docs/RELEASING.md`](docs/RELEASING.md#release-notes). A change users cannot notice (CI, tests, docs, internal
refactors) takes the `no-changelog` label or a `Changelog: none` commit trailer instead.

## Pull requests

1. Branch from `main`. Maintainers use `feat/issue-<N>-<slug>`.
2. Keep each pull request to one issue, and write `Closes #<N>` in its description.
3. Run `./scripts/ci-local.sh` and fix every `FAIL` before you push. It runs the same checks as the Linux CI job,
   and only rebuilds native code when native paths changed. Paste its summary into the pull request.
4. If you change `AGENTS.md`, `.agents/agents/` or `.agents/skills/`, run `./scripts/sync-agent-mirrors.sh` and
   `./scripts/verify-agent-parity.sh`.
5. Fill in the pull request template. A maintainer reviews the change and merges it with a merge commit once CI
   passes. Every ready pull request runs the Ubuntu, macOS and Windows CI jobs.

Commits made by AI coding agents keep the agent as author and credit the person it works for with a
`Co-authored-by:` trailer, which the hook from `./scripts/install-git-hooks.sh` adds.

## Licensing

Kggml is MIT licensed ([LICENSE](LICENSE)). By contributing you agree that your contribution is licensed under the
same terms. New or updated upstream C/C++ dependencies and new test fixtures must be recorded in [NOTICE](NOTICE),
with a license compatible with MIT; `scripts/ci/verify-licenses.sh` enforces this. Never commit secrets, signing
keys, local machine paths or model weights.
