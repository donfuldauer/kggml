### Platforms & distribution

- **iOS and macOS native code now comes with the Kotlin dependency** (#285): the Apple klibs of `kggml-runtime` and
  each engine carry their native code as static libraries, so adding `com.donfuldauer:kggml-whisper` (through
  `kggml-bom`) to a shared module is enough to build an iOS app and run `iosSimulatorArm64Test`, like on Android and
  the desktop. There is no xcframework download, Swift package, "Embed & Sign" step or `-F` search path any more.
- The dynamic xcframeworks (`GgmlRuntime`, `KggmlWhisper`, `KggmlLlama`, `KggmlDiffusion`), their zips and
  `SHA256SUMS` on GitHub releases, the root `Package.swift` with its `swiftpm/v<version>` branches and the nightly
  `snapshot-<x.y.z>` pre-releases are gone (#285): nightly snapshots on the Central Portal are complete on their own.
- **One ggml per app** (#285): an app must not ship another copy of ggml, whisper.cpp, llama.cpp or
  stable-diffusion.cpp next to Kggml. A second static copy now fails the link with duplicate-symbol errors, and
  `kggml-runtime` logs a warning once per library when another ggml is loaded dynamically in the process (README,
  "One ggml per app").
- Apple apps and Kotlin frameworks get larger: each binary that uses Kggml (an app and each of its extensions) carries
  its own copy of ggml (#285).

### Upgrading

- iOS / macOS apps (#285), when moving from 0.2.0:
  1. Remove the `downloadKggmlXcframeworks` / `fetchKggmlXcframeworks` Gradle helper, its zip URLs and SHA-256s, and
     the `-F` / `-rpath` linker options for Kotlin test executables.
  2. Remove the Kggml Swift package (the `Package.swift` dependency or the `swiftpm/v<version>` pin) from the Xcode
     project.
  3. In the app target, remove `GgmlRuntime`, `KggmlWhisper`, `KggmlLlama` and `KggmlDiffusion` from "Link Binary
     With Libraries" and "Embed Frameworks".
  4. Keep only the Kotlin framework your shared module builds (`embedAndSignAppleFrameworkForXcode`). The native code
     now comes with the Kotlin dependency. A static Kotlin framework (`isStatic = true`) also needs the system
     frameworks it uses in the app target's "Other Linker Flags": `-lc++ -framework Metal -framework MetalKit
     -framework Accelerate -framework Foundation`, plus `-framework CoreML` with `kggml-whisper`. Clean the build
     folder once.
  5. Make sure the app contains no other copy of ggml, whisper.cpp, llama.cpp or stable-diffusion.cpp (README, "One
     ggml per app").
  6. Nightly `snapshot-<x.y.z>` pre-releases with xcframeworks no longer exist; snapshots on the Central Portal are
     complete.
