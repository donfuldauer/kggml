# Releasing Kggml to Maven Central

Kggml is published to Maven Central under `com.donfuldauer` by [`release.yml`](../.github/workflows/release.yml).
One release publishes all sixteen coordinates at the `VERSION_NAME` in [`gradle.properties`](../gradle.properties).
Between releases `main` keeps `VERSION_NAME` at the next release as a `-SNAPSHOT` (`0.2.0-SNAPSHOT` after `0.1.0`),
which the [nightly snapshots](#nightly-snapshots) publish, and `LATEST_RELEASE` at the newest release, the version
the README and samples document (the docs audit checks every documented coordinate against it):

| Coordinate | Contents |
| --- | --- |
| `com.donfuldauer:kggml-bom` | BOM (`pom` packaging) constraining the fifteen libraries below |
| `com.donfuldauer:kggml-core-api` | Kotlin Multiplatform library: root + `-android`, `-jvm`, `-iosarm64`, `-iossimulatorarm64`, `-macosarm64` |
| `com.donfuldauer:kggml-runtime` | same; the `-jvm` jar carries the runtime for `linux-x86_64`, `linux-aarch64`, `windows-x86_64`, `windows-aarch64`, `macos-aarch64`; the AAR carries `arm64-v8a` and `x86_64` |
| `com.donfuldauer:kggml-runtime-vulkan` | root + `-android`, `-jvm`, `-iosarm64`, `-iossimulatorarm64`, `-macosarm64`; optional GPU add-on: the AAR carries `libggml-vulkan.so` (`arm64-v8a`, `x86_64`), the `-jvm` jar the `linux-x86_64` and `windows-x86_64` Vulkan modules (the Windows one built with the pinned Vulkan SDK, `scripts/ci/setup/windows.ps1 -Vulkan`); no-op on iOS and macOS |
| `com.donfuldauer:kggml-runtime-opencl` | root + `-android`, `-jvm`, `-iosarm64`, `-iossimulatorarm64`, `-macosarm64`; optional Android GPU add-on: the AAR carries `libggml-opencl.so` (`arm64-v8a`, `x86_64`); no-op on JVM, iOS and macOS |
| `com.donfuldauer:kggml-whisper` | root + `-android`, `-jvm`, `-iosarm64`, `-iossimulatorarm64`, `-macosarm64`; the AAR carries the whisper JNI libraries |
| `com.donfuldauer:kggml-llama` | same; the AAR carries the llama JNI libraries |
| `com.donfuldauer:kggml-llama-multimodal` | same; optional add-on of `kggml-llama` (libmtmd, #450): the AAR carries `libkggml_llama_mtmd(_jni).so`, the `-jvm` jar the desktop libraries, the Apple klibs `libkggml_llama_mtmd.a` |
| `com.donfuldauer:kggml-llama-agent` | same; optional add-on of `kggml-llama` (llama.cpp's chat parser, #407): the AAR carries `libkggml_llama_agent(_jni).so`, the `-jvm` jar the desktop libraries, the Apple klibs `libkggml_llama_agent.a` |
| `com.donfuldauer:kggml-diffusion` | same; the AAR carries the diffusion JNI libraries |
| `com.donfuldauer:kggml-diffusion-tokenizer-t5`, `-umt5`, `-qwen`, `-mistral` | same; optional tokenizer add-ons of `kggml-diffusion` (#450): each AAR carries `libkggml_diffusion_vocab_<name>(_jni).so`, the `-jvm` jar the desktop libraries, the Apple klibs `libkggml_diffusion_vocab_<name>.a` |
| `com.donfuldauer:kggml-upscaler` | same; optional ESRGAN upscaler: the AAR carries the upscaler JNI libraries, the `-jvm` jar its desktop libraries, the Apple klibs `libkggml_upscaler.a` |
| `com.donfuldauer:kggml-transcribe` | same; optional speech-to-text engine (transcribe.cpp, #402): the AAR carries `libkggml_transcribe(_jni).so`, the `-jvm` jar its desktop libraries, the Apple klibs `libkggml_transcribe.a` |
| `com.donfuldauer:kggml-transcribe-fastconformer` | same; optional add-on of `kggml-transcribe` (transcribe.cpp's FastConformer family, #403): the AAR carries `libkggml_transcribe_fastconformer(_jni).so`, the `-jvm` jar the desktop libraries, the Apple klibs `libkggml_transcribe_fastconformer.a` |
| `com.donfuldauer:kggml-model-manager` | same (pure Kotlin) |
| `com.donfuldauer:kggml-audio` | same (pure Kotlin, optional microphone capture) |

Every component has a POM (MIT license, SCM, developer), Gradle module metadata (`.module`), a `-sources.jar`, a
`-javadoc.jar` (the module's Dokka HTML API reference), `.md5`/`.sha1`/`.sha256`/`.sha512` checksums and a PGP
signature (`.asc`) on every file. The Apple klibs (`-iosarm64`, `-iossimulatorarm64`, `-macosarm64`) of
`kggml-runtime`, `kggml-whisper`, `kggml-llama`, `kggml-diffusion`, `kggml-upscaler` and `kggml-transcribe` carry their native code
as one prelinked static library each (`libkggml_runtime.a` with the app's single ggml, `libkggml_<engine>.a` with ggml left unresolved;
issue #285), so Maven Central alone delivers everything an iOS or macOS consumer needs. Nothing native is attached to
the GitHub release (0.2.0 and earlier attached iOS xcframeworks and a SwiftPM manifest).

## How it works

1. **`desktop-natives`** (`ubuntu-latest`, `windows-latest`): builds the release runtime for `linux-x86_64` and
   `windows-x86_64`, cross-compiles it for `linux-aarch64` (GNU aarch64 toolchain) and `windows-aarch64` (LLVM clang,
   MSVC ABI), builds the release whisper, llama, diffusion, upscaler and transcribe libraries against it (#389), stages each as JVM
   resources (the engines as the `jvm-engine-natives-<platform>` artifacts, one `<engine>/kggml/native/<platform>/`
   with its `index-<engine>.txt` per engine) and checks every library's machine type
   ([`check_native_arch.py`](../scripts/ci/check_native_arch.py)). The `linux-x86_64` job also builds the desktop
   Vulkan add-on module for the `kggml-runtime-vulkan` jar. Both Linux jobs build in the pinned Ubuntu 22.04
   container of [`build-linux-baseline.sh`](../scripts/ci/build-linux-baseline.sh), not on the runner's image, and
   [`audit-glibc-baseline.sh`](../scripts/ci/audit-glibc-baseline.sh) fails a library that needs more than glibc 2.35
   or GCC 12's libstdc++ (#329).
2. **`publish`** (`macos-latest`, the only host that builds every Kotlin target): builds the Apple static libraries
   (`scripts/ios/build-apple-static.sh all --rebuild`, into `build/native-apple`), then
   runs [`scripts/ci/stage-release.sh`](../scripts/ci/stage-release.sh), which
   - builds the Dokka API reference with [`scripts/ci/verify-api-docs.sh`](../scripts/ci/verify-api-docs.sh)
     (`./gradlew dokkaGenerate`: one site for every published module at `build/dokka/html`), failing on any public
     declaration without KDoc;
   - publishes every publication with `-Pkggml.release=true -Pkggml.bundleNative=true` into
     `build/kggml-staging-repo`, signed by the `kggml.publishing` convention plugin
     ([`KggmlPublishingPlugin.kt`](../build-logic/convention/src/main/kotlin/com/donfuldauer/kggml/buildlogic/KggmlPublishingPlugin.kt));
   - audits it with [`scripts/ci/verify_release.py`](../scripts/ci/verify_release.py): POM metadata, `.module`
     files and the platform components they point at (every library with its `-android`, `-jvm`, `-iosarm64`,
     `-iossimulatorarm64` and `-macosarm64` component, unless skipped), BOM constraints, sources/javadoc jars (each javadoc jar holds
     the module's Dokka HTML), checksums, every signature verified with `gpg`, and that each Apple klib of the
     runtime and the engines contains its static library (`libkggml_<name>.a`);
   - zips `build/kggml-central-bundle.zip` for the Central Publisher Portal.
3. It renders the GitHub release notes from the release's `CHANGELOG.md` section
   ([Release notes](#release-notes)) before anything is uploaded, so a broken changelog stops the release while it
   can still be fixed (a dry run without that section previews the pending fragments instead).
   On a real release, [`scripts/ci/upload-central-bundle.sh`](../scripts/ci/upload-central-bundle.sh) uploads the
   bundle and waits until Central has validated it (and, for a tag push, started publishing it). The job
   **`github-release`** then drafts the GitHub release with those notes and the [SBOMs](#sbom).
4. **`api-docs`** (real releases only, [`api-docs.yml`](../.github/workflows/api-docs.yml)): builds the versioned API
   reference from the tag, attaches its archive to the draft release and deploys it to
   <https://donfuldauer.github.io/kggml/> ([API reference](#api-reference)).
5. **`post-release`** (`ubuntu-latest`, [`post-release.yml`](../.github/workflows/post-release.yml), automatic
   releases only): waits until Maven Central serves the release, publishes the GitHub release (GitHub's Latest label
   stays on the highest published version, so a patch of an older line never takes it), closes the release's
   `v<version>` milestone, and opens the pull request that brings `main` up to date (step 4 of [Releasing a version](#releasing-a-version)).

The same staging and audit run on pull requests as a dry run with a throwaway key: the Ubuntu job of `ci.yml`
(JVM, Android and metadata components) and its macOS job (every component, including iOS). Locally:

```bash
./scripts/ci/stage-release.sh --dry-run --skip-targets ios,macos   # Linux; on macOS drop --skip-targets
```

## Before the first release

1. **Central Portal account and namespace.** Sign in at <https://central.sonatype.com>, verify the `com.donfuldauer`
   namespace (DNS TXT record on `donfuldauer.com`), and generate a user token (Account → Generate User Token).
2. **Signing key.** Create a key used only for releases, publish its public half, and export the secret half:

   ```bash
   gpg --quick-generate-key "Kggml releases <you@example.com>" rsa4096 sign 2y
   gpg --keyserver keys.openpgp.org --send-keys <KEY_ID>
   gpg --armor --export-secret-keys <KEY_ID>   # value of SIGNING_KEY
   ```

3. **Repository secrets** (Settings → Secrets and variables → Actions):

   | Secret | Value |
   | --- | --- |
   | `MAVEN_CENTRAL_USERNAME` | Central Portal user token name |
   | `MAVEN_CENTRAL_PASSWORD` | Central Portal user token password |
   | `SIGNING_KEY` | ASCII-armored secret key from step 2 |
   | `SIGNING_KEY_PASSWORD` | its passphrase |
   | `SIGNING_KEY_ID` | the 8-character short key id (last 8 hex digits) to sign with; required when `SIGNING_KEY` holds a signing subkey; may be omitted when `SIGNING_KEY` holds a single master signing key |

4. **GitHub Pages** (Settings → Pages → Build and deployment → Source: **GitHub Actions**), for the API reference
   [`api-docs.yml`](../.github/workflows/api-docs.yml) deploys. The `github-pages` environment it creates must allow
   deployments from `v*` tags (a release) and `main` (a manual run) (Settings → Environments → `github-pages` →
   Deployment branches and tags).
5. **Release GitHub App**, for the [automated release](#releasing-a-version): a GitHub App owned by the repository
   owner (Settings → Developer settings → GitHub Apps → New GitHub App; webhook off; repository permissions
   **Contents** and **Pull requests**: read and write, **Actions**, **Checks** and **Commit statuses**: read-only;
   installed on this repository only; after a permission change, accept it on the installation).
   [`auto-approve.yml`](../.github/workflows/auto-approve.yml) also uses it to approve the repository owner's pull
   requests once every check on their head is green (one of the approvals the `main` ruleset requires; CodeRabbit's
   is the other). Store its Client ID as
   the repository **variable** `RELEASE_APP_CLIENT_ID` and a private key it generated as the **secret**
   `RELEASE_APP_PRIVATE_KEY`. The workflows act through it because pull requests and tags made with the default
   `GITHUB_TOKEN` start no other workflow (no CI, no `release.yml`), and every other release write (the draft GitHub
   release in `release.yml`, the API reference archive in `api-docs.yml`, the deletion of a leftover snapshot
   pre-release in `post-release.yml`) uses it too, so no workflow grants its `GITHUB_TOKEN` `contents: write` (OpenSSF
   Scorecard Token-Permissions). If a tag ruleset restricts `v*` tags, add the
   App to its bypass list; keep it off the `main` ruleset's bypass list, so its pull requests still need a review.
   Allow auto-merge (Settings → General → Pull Requests) to let the post-release pull request merge itself once
   approved.

## Dry run

Actions → **Release (Maven Central)** → Run workflow, with **dry run** checked (the default). The run builds,
signs (with `SIGNING_KEY` if set, otherwise a throwaway key) and audits the full release and keeps
`kggml-central-bundle.zip` and the SBOMs as the `kggml-release-<sha>` workflow artifact. Nothing is
uploaded. On `main` (a `-SNAPSHOT` `VERSION_NAME`) it stages the release that snapshot leads to (`0.2.0-SNAPSHOT` ->
`0.2.0`), as the release dry-run of every pull request does. To check the bundle with Central's own validation, upload that zip by hand in the portal
(Publish → Publish Component) and drop the deployment afterwards.

Every pull request already runs the full CI matrix (Ubuntu, macOS, Windows). To run it on `main` itself, use
Actions → **CI** → Run workflow.

## SBOM

Every release carries a [CycloneDX](https://cyclonedx.org/) bill of materials per published module,
`<artifact>-<version>.cdx.json`, attached to the GitHub release (and kept in the `kggml-release-<sha>` artifact of a
dry run). [`scripts/ci/stage-release.sh`](../scripts/ci/stage-release.sh) builds them: `./gradlew cyclonedxDirectBom`
(the `org.cyclonedx.bom` plugin, root `build.gradle.kts`) lists the Maven dependencies of the published JVM and
Android variants, and [`scripts/ci/sbom.py`](../scripts/ci/sbom.py) adds the C/C++ libraries compiled into the
module's native code (the git submodules pinned under `<module>/native/third_party/`, the same pins `NOTICE` records)
as `pkg:github/<owner>/<repo>@<commit>` components, then validates each file; an invalid SBOM fails the release and
its dry run. `scripts/tests/test-sbom.sh` tests the script.

## API compatibility

Every public API change is explicit in the pull request that makes it (issue #150):

- **Kotlin ABI.** The `kggml.kmp.library` convention plugin
  ([`KggmlKmpLibraryPlugin.kt`](../build-logic/convention/src/main/kotlin/com/donfuldauer/kggml/buildlogic/KggmlKmpLibraryPlugin.kt))
  enables Kotlin ABI validation for every published library. Each module commits its reference dumps under
  `kggml-<module>/api/` (`jvm/` and `android/` `.api` files plus one `.klib.api` for the Kotlin/Native targets);
  declarations annotated with `@InternalKggmlApi` are left out. `checkKotlinAbi` runs in `./gradlew check` and fails
  on any difference. Linux and Windows hosts cannot build the Apple klibs, so there the klib part is taken from the
  committed dump; the macOS CI job runs the complete check with
  [`scripts/ci/check-kotlin-abi.sh`](../scripts/ci/check-kotlin-abi.sh).
- **C ABI.** [`scripts/ci/check-c-abi.sh`](../scripts/ci/check-c-abi.sh) lists the `kggml_*` C functions and
  `Java_com_donfuldauer_*` JNI entry points each host native library exports (test hooks `kggml_*_test_*` excluded)
  and compares them with `kggml-<module>/native/abi/lib<name>.symbols`. It runs in the `native` step of
  `./scripts/ci-local.sh` and in the Linux CI job whenever native code changes.

When a change is intended, regenerate the reference files and commit them in the same pull request:

```bash
./scripts/ci/check-kotlin-abi.sh --update   # = ./gradlew updateKotlinAbi; complete only on macOS
./scripts/ci/check-c-abi.sh --update        # after the host builds (build-host.sh of the runtime and each engine)
```

Without a macOS host, a Kotlin API change that touches the klib targets fails the macOS CI job, which then uploads
the regenerated dumps as the `kotlin-abi-dumps` artifact: copy its `kggml-*/api/` directories into the checkout and
commit them. Review the diff of the dumps: a new entry must be intended public API (otherwise make it `internal` or
`@InternalKggmlApi`), and every **removed or changed** declaration or C function is a breaking change that the pull
request description must call out.

Declarations marked `@ExperimentalKggmlApi` stay in the dumps (only `@InternalKggmlApi` is left out): they are public,
binary API, so changing them still regenerates the dumps and shows in review. The dumps do not record annotations, so
marking a declaration experimental leaves them unchanged. What makes such a change acceptable in a minor release is the
marker and its changelog entry ([README, "Versioning and API stability"](../README.md#versioning-and-api-stability)),
not a missing dump line.

### Minimum consumer Kotlin version

The Kotlin compiler Kggml is built with sets the oldest Kotlin its consumers can use (issue #246), and the README's
[Minimum Kotlin version](../README.md#minimum-kotlin-version) section states it per platform:

- **Android, JVM:** one minor version below the build's Kotlin. The Kotlin/JVM compiler reads class metadata up to
  one minor version newer than its own.
- **iOS, macOS (Kotlin/Native):** the build's own major.minor. A klib carries the compiler's ABI version
  (`abi_version` in its `default/manifest`, e.g. `2.5.0`), and Kotlin/Native refuses klibs whose ABI version is newer
  than its own (`KLIB loader: Incompatible ABI version`).

Kotlin 2.5 can write the previous klib ABI (2.4) only with `-XXLanguage:+ExportKlibToOlderAbiVersion`, an
experimental mode ([KT-76131](https://youtrack.jetbrains.com/issue/KT-76131)) the compiler reports as unsafe for
production; that warning also fails the `-Pkggml.werror=true` build. Release builds do not use it. When Kotlin
offers a stable option, set it in the `kggml.kmp.library` convention plugin and lower the README's Kotlin/Native
row. A Kotlin update in `gradle/libs.versions.toml` (`kotlin`) must update the README section in the same pull
request: `scripts/ci/verify-docs.sh` fails when the section's "built with" version or either minimum does not
follow from `kotlin`, and `scripts/ci/verify-docs.sh --fix` rewrites them (and the Kotlin badge) from `kotlin`. For a
new major version (`X.0.0`) neither can work out the Android/JVM minimum, the last minor of the previous major line:
both say so, and that row is set by hand. A release's notes should name the minimums when they rise.

### Adding a parameter to a released API

A new parameter on a public constructor or function of a module that has shipped (including data classes such as
`BackendConfig`) must not break apps compiled against the previous release. Give it a default value, add it after
the existing parameters (before a trailing lambda is fine), and annotate it with Kotlin's stable
[`@IntroducedAt`](https://github.com/Kotlin/KEEP/blob/main/proposals/KEEP-0431-version-overloading.md) (Kotlin 2.5)
carrying the `VERSION_NAME` of the release that introduces it:

```kotlin
public data class BackendConfig(
    val backend: ComputeBackend = ComputeBackend.AUTO,
    // ...the 0.1.0 parameters...
    @IntroducedAt("0.2.0") val newOption: Boolean = false,
)
```

The compiler then keeps a hidden overload with the previous signature (for a data class, of `copy` too), so the
regenerated Kotlin ABI dump only gains entries: if an old signature disappears from the dump, the change is breaking.
Parameters added in the same release share one version, and versions must ascend along the signature.
`@IntroducedAt` cannot be used on open, abstract or interface members (such as `InferenceEngine`'s functions) or
together with `@JvmOverloads`; there, add a new overload or a member with a default implementation instead.

## Releasing a version

Three workflows turn a release into one decision: merging the release pull request. Here `0.2.0` is released while
`main` is at `0.2.0-SNAPSHOT`.

1. **Prepare:** run [`prepare-release.yml`](../.github/workflows/prepare-release.yml) from `main` (Actions →
   Prepare release → Run workflow). With no version it releases `VERSION_NAME` without `-SNAPSHOT` (`0.2.0`); give
   one to release something else (`1.0.0`). It opens the pull request `release: Kggml 0.2.0` from
   `prepare-release/v0.2.0`, which sets `VERSION_NAME=0.2.0` and moves the standalone samples to it (their `kggml`
   version in `samples/*/gradle/libs.versions.toml`, [`release_versions.py`](../scripts/ci/release_versions.py)
   `set-sample-version`), and folds the pending `changelog.d/` fragments into the new `## 0.2.0` section of
   `CHANGELOG.md` ([Release notes](#release-notes)), and nothing else. Its description previews the GitHub release
   notes (cut, with a line saying so, when they are too long for a pull request description). Its CI builds the samples against its own commit (`-Pkggml.sdk=checkout`,
   [the samples' Kggml version](#the-samples-kggml-version)).
2. **Decide:** review the pull request, including the release notes preview, and polish the `CHANGELOG.md` section
   in it if needed (a summary paragraph under the heading, order and wording of the entries). Merge it once CI passes: on a `prepare-release/v*` branch `ci.yml` runs the full matrix (every platform, the release dry run, sample packaging, cross-compiles, the iOS device slice, sanitizers; [CI tiers](CI_WORKFLOWS.md#ci-tiers)), which ordinary pull requests leave to the nightly run. **Merging
   publishes `0.2.0` to Maven Central, which is permanent**: a version can never be changed or deleted. To cancel,
   close it unmerged and delete its branch. Until the release is done the nightly publishes no snapshot (its run
   summary says why).
3. **Tag and publish (automatic):** [`tag-release.yml`](../.github/workflows/tag-release.yml) tags the pull request's
   merge commit `v0.2.0` (the commit from the merge event, after checking `VERSION_NAME` there), and the tag runs
   [`release.yml`](#how-it-works). It uploads the bundle as an **automatic** deployment (Central publishes it as soon
   as validation passes; the deployment shows under <https://central.sonatype.com/publishing/deployments>) and drafts
   the GitHub release.
4. **Update `main` (automatic):** [`post-release.yml`](../.github/workflows/post-release.yml) waits until Maven Central
   serves every coordinate, publishes the GitHub release, closes the
   `v0.2.0` milestone (`scripts/issue-milestone.sh close`; issues still open in it are reported as a warning in the
   run: move them to the next release milestone), and opens `release: main after Kggml 0.2.0`: `VERSION_NAME=0.3.0-SNAPSHOT`, `LATEST_RELEASE=0.2.0`, every documented
   coordinate at `0.2.0` (README, module and sample READMEs, the samples' `kggml` version in
   `gradle/libs.versions.toml`, the `kggmlVersion` README snippet;
   [`release_versions.py`](../scripts/ci/release_versions.py) `set-latest-release`, which follows
   `scripts/ci/verify-docs.sh`'s rules). Approve it; with auto-merge allowed it
   merges itself once CI passes. The next nightly publishes `0.3.0-SNAPSHOT`. Its job `samples-at-tag`
   ([`samples-at-tag.yml`](../.github/workflows/samples-at-tag.yml)) then builds the samples of `v0.2.0` against
   `0.2.0` on Maven Central, as a user who checks the tag out does: on Linux, and on macOS with both samples' iOS
   frameworks and Xcode apps, from the Apple klibs alone. A failure there cannot undo the release: open an
   issue (`bug`, `mod:samples`) and, if the release itself is broken, make a patch release. Dispatch
   `samples-at-tag.yml` with a tag to re-check any published release.

### Release notes

Each release's GitHub release notes are rendered from its section of [`CHANGELOG.md`](../CHANGELOG.md) by
[`scripts/ci/release_notes.py`](../scripts/ci/release_notes.py) and the template
[`scripts/ci/release-notes-template.md`](../scripts/ci/release-notes-template.md), so every release has the same
comprehensive layout: summary, BOM snippet and minimum Kotlin versions, published coordinates, highlights (New APIs,
Fixes, Performance, Platforms & distribution), "Security" (the vulnerabilities the release fixes, with their
advisory or CVE ids), "Upgrading from <previous>", "iOS & macOS" (nothing to download) and the SBOMs,
the pinned upstream libraries with the ones bumped since the previous release marked (from both tags' `NOTICE`),
"Quality & tooling", the known limitations and the compare link.

- **While developing:** every pull request with a change users can notice adds a fragment,
  `changelog.d/<name>.md`, with `### New APIs` / `### Fixes` / `### Security` / `### Performance` / `### Platforms & distribution` /
  `### Upgrading` / `### Internal` headings and bullets under them ([`changelog.d/README.md`](../changelog.d/README.md)).
  `release_notes.py check` (every pull request, job `changelog` of `repo-hygiene.yml`; `./scripts/ci-local.sh`)
  requires one when a change touches a published module's main sources, native code (not its tests or submodule
  pins), API dumps or build file, and an `### Upgrading` entry when a line of an API dump (`kggml-*/api/`,
  `kggml-*/native/abi/*.symbols`) is removed or changed. The pull request label `no-changelog` (read when the job
  runs: re-run the job after adding it) or a `Changelog: none` commit trailer waives it for a change users cannot
  notice. Limitations live in [`docs/KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md), edited by the pull request that
  adds or removes one.
- **Preparing the release:** `prepare-release.yml` runs `release_notes.py release <version>`: the fragments, each
  section's entries in file name order, become the `## <version> — <date>` section with the current known
  limitations, and the fragments are deleted. It fails when there are no fragments. A summary paragraph can be added
  beforehand as a fragment with a `### Summary` heading, or written into the section in the release pull request.
- **Publishing:** `release.yml` runs `release_notes.py render <version> --require-previous` and drafts the GitHub
  release with the result; `post-release.yml` copies the section of a release made from a maintenance branch into
  `main`'s `CHANGELOG.md`. To fix the notes of a published release, edit the GitHub release by hand and correct its
  `CHANGELOG.md` section in a pull request.

#### Manual check: published release notes

During the owner's release acceptance, open the new GitHub release and compare it with the notes `release.yml` renders,
reproduced locally on the release tag with the previous release's tag present (without it the upstream "bumped" marks
are left out):

```bash
git fetch --tags origin && git checkout v<version>
python3 scripts/ci/release_notes.py render <version> --require-previous
```

The text must be the same (the release's `CHANGELOG.md` section rendered through the template, nothing else), with every vulnerability the release fixes listed
under "Security" with its advisory or CVE id. A difference means `release.yml` drafted the notes from something other
than the tag's `CHANGELOG.md`; fix the release by hand and open an issue.

Preview the next release's notes, or render a published one, locally:

```bash
python3 scripts/ci/release_notes.py render 0.3.0 --unreleased
python3 scripts/ci/release_notes.py render 0.2.0
```

A change to the layout goes into the template (the coordinates table must list every artifact the BOM publishes, or
rendering fails); `scripts/tests/test-release-notes.sh` tests the tool.

### The samples' Kggml version

The standalone samples (`samples/kggml-showcase`, `samples/whisper-only-minimal`) choose where Kggml comes from with
the Gradle property `kggml.sdk` (or the environment variable `KGGML_SDK`), in their `settings.gradle.kts`
([samples/README.md](../samples/README.md)):

- `checkout`: the Kggml checkout that contains the sample, as a Gradle included build (`includeBuild("../..")`): its
  projects replace the `com.donfuldauer` modules, and the sample uses the checkout's host native builds and Apple
  static libraries (`build/native-apple`, from `scripts/ios/build-apple-static.sh`; the iOS link tasks fail early
  naming that script when they are missing). The default inside a checkout whose `VERSION_NAME` is a `-SNAPSHOT`: `main` and every
  development branch, so a library change that breaks a sample fails its own pull request, and new API is usable in
  the samples as soon as it merges. The sample's Gradle, Kotlin and AGP versions must match the checkout's.
- `central`: Maven Central, at the version `kggml` in the samples' `gradle/libs.versions.toml`. The default anywhere
  else: a release tag or release pull request commit, or a sample copied out of the repository.

That `kggml` version is exact, and the docs audit checks it: `LATEST_RELEASE` while `VERSION_NAME` is a `-SNAPSHOT`
(post-release's `set-latest-release` keeps it there; it only serves `kggml.sdk=central`, which `main`'s sample code,
possibly using unreleased API, does not support), and `VERSION_NAME` on a release commit: the release pull request
moves the samples to the release it makes (`release_versions.py set-sample-version`), so the tag builds them against
that release from Maven Central. CI builds every sample with `-Pkggml.sdk=checkout`, the release pull request's too,
and after a release [`samples-at-tag.yml`](../.github/workflows/samples-at-tag.yml) builds the tag's samples with
`-Pkggml.sdk=central` ([`scripts/ci/samples-at-tag.sh`](../scripts/ci/samples-at-tag.sh)).

The App's tags are not signed with a personal key; the release pull request (who approved and merged it) and the
signed artifacts on Maven Central are the release record. A step that failed can be re-run from its workflow run, or:

- `release.yml` failed after the upload (the draft release, the API reference, post-release): use **Re-run failed
  jobs**, never "Re-run all jobs". The upload is in the `publish` job, which is not repeated.
- `release.yml`'s `publish` job failed at the upload although Central received the bundle (its answer was lost, or it
  was still validating after 30 minutes): look the deployment up in the
  [Central Portal](https://central.sonatype.com/publishing/deployments). Once Maven Central serves the release, re-run
  the failed jobs: the upload is skipped and the later jobs run. Until then a second upload would be rejected, since a
  published version can never be replaced.
- `tag-release.yml` failed: tag the release pull request's merge commit by hand (below) and push the tag.
- `post-release.yml` timed out waiting for Maven Central, or the release was `USER_MANAGED`: run it from Actions →
  Post-release → Run workflow with the tag (`v0.2.0`) once Central serves the release. A re-run skips what is
  already done (a published GitHub release stays published).
- `post-release.yml` stopped because `post-release/v0.2.0` already exists: an earlier run pushed it. Look for its
  pull request (Pull requests, filter `head:post-release/v0.2.0`, open and closed). If one is open, review and merge
  it. If it was closed unmerged, or there is none (the earlier run failed after pushing the branch but before
  opening the pull request), delete the branch (`git push origin --delete post-release/v0.2.0`, or the closed pull
  request's "Delete branch" button), then run Post-release again.

`main`'s next version after the release is the next minor (`0.3.0-SNAPSHOT`). Before a major release, set
`VERSION_NAME=1.0.0-SNAPSHOT` in an ordinary pull request (or give `1.0.0` to `prepare-release.yml`). A fix for an
older line is a [patch release](#patch-releases) instead.

### By hand

Without the App, the same steps work by hand: a pull request into `main` that sets `VERSION_NAME=0.2.0` and pins the
samples to it (`python3 scripts/ci/release_versions.py set-version 0.2.0` and `set-sample-version 0.2.0`: the docs
audit requires the samples at `VERSION_NAME` on a release commit); once merged, tag its merge commit (by its SHA, not `origin/main`, which a later merge may have moved):

```bash
git fetch origin
sha="$(gh api repos/donfuldauer/kggml/pulls/<release PR> --jq .merge_commit_sha)"
version="$(git show "${sha}:gradle.properties" | sed -n 's/^VERSION_NAME=//p')"   # 0.2.0
git tag -s "v${version}" -m "Kggml ${version}" "${sha}"
git push origin "v${version}"
```

`release.yml` fails if the tag and `VERSION_NAME` differ. Without the App, `post-release.yml` stops at its App token
step, so finish step 4 by hand once `0.2.0` is on Maven Central and `release.yml` has finished: publish the draft GitHub release, close its milestone (`./scripts/issue-milestone.sh close v0.2.0`;
nothing to do when there is none), then open a pull request into `main` with these changes:

```bash
git fetch origin --tags
git switch -c post-release/v0.2.0 origin/main
python3 scripts/ci/release_versions.py set-latest-release 0.2.0
# Only when main was preparing this release (VERSION_NAME still reads 0.2.0); otherwise leave it.
if [[ "$(python3 scripts/ci/release_versions.py get VERSION_NAME)" == 0.2.0 ]]; then
  python3 scripts/ci/release_versions.py set-version 0.3.0-SNAPSHOT
fi
```

A manual dispatch of `release.yml` with **dry run** unchecked on a `v*` tag does the same as the tag push, but
publishes **user-managed** by default: when it reports `VALIDATED`, review the deployment under
<https://central.sonatype.com/publishing/deployments> and press **Publish**, then run `post-release.yml` with the tag
(it needs the release App; without it, finish by hand as above). Choose `AUTOMATIC` to publish (and, with the App, run
`post-release.yml`) as a tag push does.

## Patch releases

`main` is already at the next minor version (`0.2.0-SNAPSHOT` after `0.1.1`), so a fix that must ship as `0.1.2` is
released from a maintenance branch of the `0.1` line, cut from its latest tag. The `0.2.0-SNAPSHOT` already
published does not get in the way: Maven orders `0.1.2` before it, and Central keeps snapshots and releases apart.

1. Create the maintenance branch once per minor line, from its latest release tag (`v0.1.1` in this example; a
   line with a single release starts from that tag, e.g. `v0.1.0`), and push it:

   ```bash
   git switch -c release/0.1.x v0.1.1
   git push -u origin release/0.1.x
   ```

   Later patch releases of `0.1` reuse it. The release runs the workflows of the branch (a dispatch and a tag use the
   workflow files of their ref), so the branch needs this release tooling. If the starting tag predates it (true of
   `v0.1.0`), the branch's first pull request takes `.github/workflows/{prepare,tag,post}-release.yml`,
   `release.yml`, `desktop-natives.yml`, `api-docs.yml` and the `scripts/ci/` helpers they call from `main`; a dry-run dispatch of
   `release.yml` on the branch then shows the tooling works before anything is tagged.
2. Open pull requests **into `release/0.1.x`** (CI runs on pull requests into any branch): cherry-pick the fix from
   `main` (`git cherry-pick -x <sha>`), or, if `main` has moved on too far, write it on the branch and port it to
   `main` separately. The fix's changelog fragment comes along with it and goes into the patch release's
   `CHANGELOG.md` section; `main` keeps its own copy, so the next minor release lists the fix too (delete it from
   `changelog.d/` on `main` if that is not wanted). A branch cut from a tag older than `CHANGELOG.md` (`v0.2.0` and
   earlier) gets a one-line release note unless its first pull request also takes `CHANGELOG.md`, `changelog.d/`,
   `docs/KNOWN_LIMITATIONS.md` and `scripts/ci/release_notes.py` with its template from `main`.
3. Run `prepare-release.yml` from `release/0.1.x` (Run workflow → Use workflow from: `release/0.1.x`). It proposes
   the next patch (`0.1.2`; the branch's `VERSION_NAME` is its last release, since it publishes no snapshots) and
   opens the release pull request into `release/0.1.x`. Merging it tags, publishes and runs `post-release.yml` as
   above.
4. `post-release.yml` opens the pull request into `main` only when `0.1.2` is now the newest release (no `0.2.0` yet):
   `LATEST_RELEASE=0.1.2` and the documented coordinates. `VERSION_NAME` on `main` stays
   `0.2.0-SNAPSHOT`. When a newer minor is already released, `main` keeps documenting that one and no pull request is
   opened. Port the fix itself to `main` too if step 2 did not come from `main`.

Snapshots are published from `main` only, never from a maintenance branch.

## API reference

<https://donfuldauer.github.io/kggml/> documents the newest release: its version is shown next to the name and
selected in a version dropdown, which also lists every older release with an API reference (`0.2.0` onward; `0.1.0`
had none) and keeps the page when it exists in the version picked. It is Dokka's versioning plugin, configured in the
root [`build.gradle.kts`](../build.gradle.kts): the site's root is the version built (`VERSION_NAME`, so a local
`./gradlew dokkaGenerate` shows `0.3.0-SNAPSHOT`), and the sites passed with `-Pkggml.dokkaOlderVersionsDir=<dir>`
(one subdirectory per version) are copied under `older/<version>/`, their dropdowns rewritten to list every version.

[`api-docs.yml`](../.github/workflows/api-docs.yml) runs [`scripts/ci/api-docs.sh`](../scripts/ci/api-docs.sh) at the
release tag. Each release's own site is kept as the asset `kggml-api-docs-<version>.zip` of its GitHub release: the
script downloads the older releases' archives, builds the site, checks the label, the dropdown and every older
version, and attaches the new archive to the release, where the next release finds it. `release.yml` calls it for
every real release; a patch of an older line (`0.2.1` after `0.3.0`) adds its archive and redeploys the newest release,
now listing it, so the site's root never goes back to an older line.

The site carries Kggml's branding: the logo (switching with Dokka's light / dark theme), the accent colour, favicons,
link-preview tags, the footer and a header link to the repository, configured in the root `build.gradle.kts` and,
for each module's own site (its `-javadoc.jar`), in `KggmlPublishingPlugin`, from
[`docs/api/`](../docs/api/) and [`docs/assets/logo/`](../docs/assets/logo/). `api-docs.sh` copies the stylesheet and
images into every site it handles, so the sites of releases built before the branding show the current logo, accent
colour and favicon too (their footers and link-preview tags stay as built). The link-preview image
(`docs/api/images/kggml-social.png`) is also the one to upload as the repository's social preview (Settings → General
→ Social preview).

Run it by hand (Actions → API reference → Run workflow, from `main`) to redeploy the site, e.g. after a failed
deployment (an empty tag means the newest tag with a GitHub release), or to add the archive of a release made before
it existed: give the tag, and a release tagged before the build configured versions (`v0.2.0`) is built with
[`scripts/ci/dokka-versioning.init.gradle`](../scripts/ci/dokka-versioning.init.gradle). A release missing its archive
is left out of the dropdown (the run's log names it) until such a run adds it. Locally:

```bash
# This checkout's tooling against a separate checkout of the tag (v0.2.0 predates the script);
# writes build/api-docs/site and the archive, uploads nothing
git worktree add --detach ../kggml-v0.2.0 v0.2.0
./scripts/ci/api-docs.sh --tag v0.2.0 --src ../kggml-v0.2.0 --out build/api-docs
```

## Nightly snapshots

[`snapshot.yml`](../.github/workflows/snapshot.yml) publishes every coordinate as a `-SNAPSHOT` to the Central
Portal snapshot repository, `https://central.sonatype.com/repository/maven-snapshots/`, with
[`scripts/ci/publish-snapshot.sh`](../scripts/ci/publish-snapshot.sh). It runs after each **successful** nightly
`ci.yml` run on `main`, so a snapshot is always a commit that passed the full matrix (a failed nightly publishes
nothing that night). Actions → **Snapshot** → Run workflow publishes one by hand from `main`; with **dry run** checked
it runs on any branch and only keeps the build-local repository as a workflow artifact.

- **Version:** `VERSION_NAME` on `main`, the next release as a `-SNAPSHOT` (`0.2.0-SNAPSHOT`). Between a release
  commit and the next-development-version change (steps 1 and 4 of [Releasing a version](#releasing-a-version))
  `VERSION_NAME` has no `-SNAPSHOT` and the nightly publishes nothing.
- **Contents:** the same Maven artifacts as a release, with every native library bundled, Dokka source links pointing
  at `main`, and PGP signatures when `SIGNING_KEY` is set. The Apple klibs carry their static libraries as in a
  release, so the snapshot repository alone is a complete snapshot on every platform, iOS included.
- **No pre-release:** nightlies before #285 also put the iOS xcframeworks on a rolling GitHub pre-release,
  `snapshot-<x.y.z>`. That is gone; `post-release.yml` deletes one an earlier nightly left once its line is released.
- **Setup:** snapshots must be enabled for the `com.donfuldauer` namespace (Central Portal → Namespaces → the
  namespace's menu → **Enable SNAPSHOTs**). The workflow uses the same `MAVEN_CENTRAL_USERNAME` /
  `MAVEN_CENTRAL_PASSWORD` token and optional signing secrets as `release.yml`.
- **No changes, no publish:** each real publish uploads a
  `snapshot-published-<version>-<commit>` workflow artifact (kept 90 days, like the snapshot). A nightly whose commit
  and version already have one skips the build and says so in the run summary, so a quiet night costs one short
  Ubuntu job. A manual dispatch always publishes.
- **Nothing to approve:** snapshots skip Central's release validation and the **Publish** step, and Central removes
  them after about 90 days.

Consumers add the repository, limited to Kggml, and use the snapshot version from the run's summary:

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        mavenCentral()
        maven("https://central.sonatype.com/repository/maven-snapshots/") {
            mavenContent { snapshotsOnly() }
            content { includeGroup("com.donfuldauer") }
        }
    }
}

// build.gradle.kts
val kggmlVersion = "0.2.0-SNAPSHOT"
dependencies {
    implementation(platform("com.donfuldauer:kggml-bom:$kggmlVersion"))
    implementation("com.donfuldauer:kggml-whisper")
}
```

Gradle checks a snapshot for updates at most once every 24 hours; `--refresh-dependencies` fetches the newest one at
once.
