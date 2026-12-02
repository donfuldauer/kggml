# Releasing Kggml to Maven Central

Kggml is published to Maven Central under `com.donfuldauer` by [`release.yml`](../.github/workflows/release.yml).
One release publishes all nine coordinates at the `VERSION_NAME` in [`gradle.properties`](../gradle.properties):

| Coordinate | Contents |
| --- | --- |
| `com.donfuldauer:kggml-bom` | BOM (`pom` packaging) constraining the eight libraries below |
| `com.donfuldauer:kggml-core-api` | Kotlin Multiplatform library: root + `-android`, `-jvm`, `-iosarm64`, `-iossimulatorarm64`, `-macosarm64` |
| `com.donfuldauer:kggml-runtime` | same (with `-macosarm64`); the `-jvm` jar carries the runtime for `linux-x86_64`, `linux-aarch64`, `windows-x86_64`, `windows-aarch64`, `macos-aarch64`; the AAR carries `arm64-v8a` and `x86_64` |
| `com.donfuldauer:kggml-runtime-vulkan` | root + `-android`, `-jvm`, `-iosarm64`, `-iossimulatorarm64`; optional GPU add-on: the AAR carries `libggml-vulkan.so` (`arm64-v8a`, `x86_64`), the `-jvm` jar the `linux-x86_64` and `windows-x86_64` Vulkan modules (the Windows one built with the pinned Vulkan SDK, `scripts/ci/setup/windows.ps1 -Vulkan`); no-op on iOS |
| `com.donfuldauer:kggml-runtime-opencl` | root + `-android`, `-jvm`, `-iosarm64`, `-iossimulatorarm64`; optional Android GPU add-on: the AAR carries `libggml-opencl.so` (`arm64-v8a`, `x86_64`); no-op on JVM and iOS |
| `com.donfuldauer:kggml-whisper` | root + `-android`, `-jvm`, `-iosarm64`, `-iossimulatorarm64`; the AAR carries the whisper JNI libraries |
| `com.donfuldauer:kggml-llama` | same; the AAR carries the llama JNI libraries |
| `com.donfuldauer:kggml-diffusion` | same; the AAR carries the diffusion JNI libraries |
| `com.donfuldauer:kggml-model-manager` | same (pure Kotlin) |

Every component has a POM (MIT license, SCM, developer), Gradle module metadata (`.module`), a `-sources.jar`, a
`-javadoc.jar` (the module's Dokka HTML API reference), `.md5`/`.sha1`/`.sha256`/`.sha512` checksums and a PGP
signature (`.asc`) on every file. The iOS xcframeworks (`GgmlRuntime`, `KggmlWhisper`, `KggmlLlama`,
`KggmlDiffusion`) are attached to a draft GitHub release with a `SHA256SUMS` file and the SwiftPM manifest
(`Package.swift`) generated from it.

## How it works

1. **`desktop-natives`** (`ubuntu-latest`, `windows-latest`): builds the release runtime for `linux-x86_64` and
   `windows-x86_64`, cross-compiles it for `linux-aarch64` (GNU aarch64 toolchain) and `windows-aarch64` (LLVM clang,
   MSVC ABI), stages each as JVM resources and checks every library's machine type
   ([`check_native_arch.py`](../scripts/ci/check_native_arch.py)). The `linux-x86_64` job also builds the desktop
   Vulkan add-on module for the `kggml-runtime-vulkan` jar.
2. **`publish`** (`macos-latest`, the only host that builds every Kotlin target): builds the iOS xcframeworks, then
   runs [`scripts/ci/stage-release.sh`](../scripts/ci/stage-release.sh), which
   - builds the Dokka API reference with [`scripts/ci/verify-api-docs.sh`](../scripts/ci/verify-api-docs.sh)
     (`./gradlew dokkaGenerate`: one site for every published module at `build/dokka/html`), failing on any public
     declaration without KDoc;
   - publishes every publication with `-Pkggml.release=true -Pkggml.bundleNative=true` into
     `build/kggml-staging-repo`, signed by the `kggml.publishing` convention plugin
     ([`KggmlPublishingPlugin.kt`](../build-logic/convention/src/main/kotlin/com/donfuldauer/kggml/buildlogic/KggmlPublishingPlugin.kt));
   - audits it with [`scripts/ci/verify_release.py`](../scripts/ci/verify_release.py): POM metadata, `.module`
     files and the platform components they point at, BOM constraints, sources/javadoc jars (each javadoc jar holds
     the module's Dokka HTML), checksums, and every signature verified with `gpg`;
   - zips `build/kggml-central-bundle.zip` for the Central Publisher Portal.
3. It zips the xcframeworks, writes `SHA256SUMS`, and regenerates the root `Package.swift` from them with
   [`scripts/ci/swift_package.py`](../scripts/ci/swift_package.py) (one remote `binaryTarget` per zip, checksum = the
   zip's SHA-256), audited with `swift_package.py check` and `swift package dump-package`. Every release dry-run
   (`stage-release.sh`, also on pull requests) audits the committed `Package.swift`: generated form, one release, not
   newer than `VERSION_NAME`.
4. On a real release, [`scripts/ci/upload-central-bundle.sh`](../scripts/ci/upload-central-bundle.sh) uploads the
   bundle and waits until Central has validated it, and the job drafts the GitHub release. It then commits the new
   `Package.swift` on top of the tag and pushes it as `swiftpm/v<version>` (the branch SwiftPM users pin; the tag
   itself cannot hold checksums of binaries built from it) and as `release/swiftpm-v<version>`, opened as a pull
   request into `main`.
5. **`api-docs`** (`ubuntu-latest`, real releases only): deploys the Dokka site, uploaded by `publish` as the GitHub
   Pages artifact, to <https://donfuldauer.github.io/kggml/>.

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

4. **GitHub Pages** (Settings → Pages → Build and deployment → Source: **GitHub Actions**), for the API reference the
   `api-docs` job deploys. The `github-pages` environment it creates must allow deployments from `v*` tags
   (Settings → Environments → `github-pages` → Deployment branches and tags).

## Dry run

Actions → **Release (Maven Central)** → Run workflow, with **dry run** checked (the default). The run builds,
signs (with `SIGNING_KEY` if set, otherwise a throwaway key) and audits the full release and keeps
`kggml-central-bundle.zip` and the xcframework zips as the `kggml-release-<sha>` workflow artifact. Nothing is
uploaded. To check the bundle with Central's own validation, upload that zip by hand in the portal
(Publish → Publish Component) and drop the deployment afterwards.

Every pull request already runs the full CI matrix (Ubuntu, macOS, Windows). To run it on `main` itself, use
Actions → **CI** → Run workflow.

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

1. Set `VERSION_NAME` in `gradle.properties` (no `-SNAPSHOT`) and merge that change.
2. Tag the merge commit and push the tag:

   ```bash
   git tag -s v0.1.0 -m "Kggml 0.1.0"
   git push origin v0.1.0
   ```

   The workflow fails if the tag and `VERSION_NAME` differ.
3. The run uploads the bundle as a **user-managed** deployment. When it reports `VALIDATED`, review it under
   <https://central.sonatype.com/publishing/deployments> and press **Publish**. Publishing to Maven Central is
   permanent: a version can never be changed or deleted.
4. Publish the draft GitHub release the workflow created (it holds the iOS xcframeworks). The `Package.swift`
   URLs resolve only once it is published.
5. Merge the `release: SwiftPM manifest for v<version>` pull request, so `main` names the new release. Keep the
   `swiftpm/v<version>` branch: SwiftPM users pin it.

A manual dispatch with **dry run** unchecked on a `v*` tag does the same and can choose `AUTOMATIC` publishing,
which skips step 3.
