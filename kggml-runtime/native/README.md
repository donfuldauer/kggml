# kggml-runtime native layer

This is the CMake build for the one shared `ggml` runtime used by every Kggml engine. It builds upstream
[`ggml`](https://github.com/ggml-org/ggml), pinned to `v1.1.1` /
`bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4` (see `NOTICE`), into **shared** libraries. It also builds the
`kggml_runtime` C ABI. Engines (`whisper.cpp`, `llama.cpp`, `stable-diffusion.cpp`) link these libraries
dynamically and never carry their own copy of ggml.

## Layout

| Path | Contents |
| --- | --- |
| `third_party/ggml/` | Upstream ggml git submodule (`git submodule update --init --recursive`) |
| `include/kggml_runtime.h` | Public C ABI: init/shutdown (refcounted), backends, backend modules (`kggml_runtime_load_backend`, `kggml_runtime_load_cpu_backend`), P-core count, versions, last error |
| `jni/kggml_runtime_jni.cpp` | JNI bridge (`libkggml_runtime_jni`) for the Kotlin bindings on Android + JVM Desktop; links `kggml_runtime` dynamically (`KGGML_RUNTIME_BUILD_JNI`, ON when JNI headers are found / on Android, never on iOS) |
| `src/` | Implementation. `guard.hpp` holds the FFI exception firewall. `kggml_runtime_testing.h` holds the test-only fault hooks |
| `tests/` | GoogleTest/CTest suite (`-DKGGML_RUNTIME_BUILD_TESTS=ON`; GoogleTest v1.18.0 via FetchContent) |
| `cmake/kggml-version.cmake` | `KGGML_VERSION`, read from `VERSION_NAME` in `gradle.properties` (the one place the version is set); the runtime and every engine use it as their CMake project version. `-DKGGML_VERSION=x.y.z` overrides it outside the repository. |
| `cmake/kggml-runtime-config.cmake.in` | Installed package: `find_package(kggml-runtime)` → `kggml::runtime`, `kggml::ggml` |
| `scripts/` | `build-host.sh`, `build-android.sh`, `build-ios-xcframework.sh`, `build-windows-arm64.cmd` |

## Outputs

| Platform | Artifacts |
| --- | --- |
| Linux / macOS / Windows | `libggml-base`, `libggml-cpu`, `libggml` (+ `libggml-metal`/`-blas` on macOS, `libggml-vulkan` when enabled), `libkggml_runtime`, `libkggml_runtime_jni` |
| Android (`arm64-v8a`, `x86_64`) | Same libraries with unversioned sonames (`libggml.so`, `libkggml_runtime.so`, `libkggml_runtime_jni.so`, …), 16 KB page aligned, `c++_shared` STL. The CPU backend is not one `libggml-cpu.so` but runtime-loaded modules: seven `libggml-cpu-android_<variant>.so` on `arm64-v8a`, one `libggml-cpu.so` on `x86_64` (see [CPU backend variants](#cpu-backend-variants-android)) |
| iOS (device, simulator arm64), macOS arm64 | `GgmlRuntime.xcframework`. Each slice is one dynamic framework that holds ggml, its backends and `kggml_runtime` (`KGGML_RUNTIME_MONOLITHIC=ON`); the `macos-arm64` slice serves the Kotlin/Native `macosArm64` target |

On desktop and Apple builds `GGML_BACKEND_DL` is OFF, so the runtime's own backends are linked directly and
`libkggml_runtime` has `NEEDED` entries on `libggml`, `libggml-base` and `libggml-cpu`. On Android
(`KGGML_CPU_BACKEND_DL`, below) only `libggml` and `libggml-base` are linked and the CPU backend is loaded with
`dlopen`. The other modules loaded with `dlopen` are the optional GPU add-ons (`:kggml-runtime-vulkan`,
`:kggml-runtime-opencl`), which the Kotlin loaders register through `kggml_runtime_load_backend`. `libkggml_runtime`
defines no `ggml_*` symbols. CI checks all of this with `readelf`/`nm`/`otool` (`scripts/ci/audit-android-linkage.sh`
for Android).

## CPU backend variants (Android)

A single CPU build has to pick one instruction set: a baseline build gives up the dot product, i8mm, SVE and SME
kernels newer phones have, and a higher one crashes with `SIGILL` on older cores (ARMv8.0 / 8.1: Cortex-A53, A57, A72,
A73 have no dot product). So on Android (`KGGML_CPU_BACKEND_DL`, ON by default only there) ggml is built with
`GGML_BACKEND_DL` and the CPU backend becomes modules that nothing links:

- `arm64-v8a` (`GGML_CPU_ALL_VARIANTS`): `libggml-cpu-android_armv8.0_1.so` (NEON), `armv8.2_1` (+dotprod),
  `armv8.2_2` (+fp16), `armv8.6_1` (+i8mm), `armv9.0_1` (+SVE2), `armv9.2_1` (+SVE, SME) and `armv9.2_2`, each about
  0.9 MB stripped.
- `x86_64`: one SSE4.2 baseline `libggml-cpu.so`.

`kggml_runtime_load_cpu_backend()` (called by `kggml_runtime_init()`, and first thing by the Android Kotlin loader,
before the GPU add-ons) `dlopen`s each module next to `libkggml_runtime` (or by plain file name, which the Android
linker resolves inside the APK too, so `useLegacyPackaging = false` works), asks its `ggml_backend_score()` whether
this CPU supports it, keeps the highest score and registers that module with `ggml_backend_load()`. The file names
come from the build (`kggml_cpu_variants.h`, generated from ggml's `ggml-cpu*` targets). It logs the choice
(logcat tag `kggml`: `using ggml CPU backend libggml-cpu-android_armv8.6_1.so (score 15)`), and
`kggml_runtime_cpu_backend_variant()` / `KggmlRuntime.info().cpuBackendVariant` report it.

For benchmarks, `KGGML_CPU_VARIANT=<file name substring>` (for example `armv8.2_2`) prefers that variant when this CPU
supports it; otherwise it is ignored with a logged warning. On a device set it for the app process, e.g. with
`Os.setenv("KGGML_CPU_VARIANT", "armv8.2_2", true)` before the first Kggml call.

Engines link `kggml::ggml` without the CPU backend in this layout, so code calling `ggml-cpu.h` functions directly
would not link. whisper.cpp and llama.cpp only use the backend registry; stable-diffusion.cpp's direct calls
(`ggml_backend_cpu_init`, `ggml_backend_is_cpu`, `ggml_backend_cpu_set_n_threads`, `ggml_cpu_has_*`) are mapped onto
the registry by a generated header in `:kggml-diffusion` when the runtime package reports `KGGML_CPU_BACKEND_DL`.

A Linux or macOS host build can use the same layout (`-DKGGML_CPU_BACKEND_DL=ON`; every x86 variant on x86_64) to
run the loader under CTest (`tests/test_cpu_backend.cpp`, `tests/test_cpu_variant.cpp`).

Manual check (deferred, `docs/MANUAL_VERIFICATION.md`): install the showcase on a phone with i8mm (for example a
Galaxy S22+, Snapdragon 8 Gen 1) and on an ARMv8.0 device (Cortex-A53, e.g. a low-end phone or a Raspberry Pi 3 with
Android), open any engine screen and run `adb logcat -s kggml`. The S22+ logs `libggml-cpu-android_armv8.6_1.so`, the
ARMv8.0 device logs `libggml-cpu-android_armv8.0_1.so` and transcribes without crashing.

## iOS CPU target

Without `-mcpu`, Apple clang targets the A7 for `arm64-apple-ios`, which leaves `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC`
undefined and compiles ggml's FP16 vector paths out. The iOS 16.4 deployment target (`CMAKE_OSX_DEPLOYMENT_TARGET`)
already excludes every CPU older than the A11, so the `ios-base` preset of this module and of `:kggml-whisper`,
`:kggml-llama` and `:kggml-diffusion` sets `CMAKE_C_FLAGS` / `CMAKE_CXX_FLAGS` to `-mcpu=apple-a11` (device and
simulator slices; the simulator runs on Apple silicon). Raise both values together: iOS 18, for example, drops the
A11, so `apple-a12`. Never go above the deployment target's floor: dot product needs the A13 and int8 matmul the A15,
and a higher `-mcpu` crashes supported devices with `SIGILL`. Each module's first-party sources fail the iOS build with
`#error` when the macro is missing, so a preset or script change that drops the flag cannot ship silently.

Manual check (deferred, `docs/MANUAL_VERIFICATION.md`): build the showcase twice for a real iPhone, once from the
commit before #161 and once after (`./scripts/ios/build-xcframeworks.sh all --rebuild` at each commit, so the
second build does not reuse the first one's frameworks, then the Xcode project), pick `CPU_ONLY` in
the Backends screen, and run the same whisper transcription and llama generation three times each. Record the
transcription time and tokens/s of both builds in the issue; the A11+ build must be no slower.

## ggml ABI: `GGML_MAX_NAME`

ggml is built with **`GGML_MAX_NAME=128`** (upstream default: 64). The value sizes `char name[GGML_MAX_NAME]`
inside `struct ggml_tensor`, so it changes the struct's layout: ggml itself and **every** translation unit that
includes `ggml.h` (whisper.cpp, llama.cpp, stable-diffusion.cpp, the Kggml wrappers, JNI bridges and tests) must
use the same value, or they read each other's tensors at the wrong offsets. 128 is required by
`stable-diffusion.cpp` (`static_assert(GGML_MAX_NAME >= 128)` in `src/ggml_extend.hpp`; its tensor names exceed 64
characters) and is what its upstream build uses; whisper.cpp and llama.cpp work with any value >= 64.

How it is propagated:

- `CMakeLists.txt` adds `GGML_MAX_NAME=128` as a **PUBLIC** compile definition to every ggml target
  (`ggml-base`, `ggml`, `ggml-cpu`, backends) and to `kggml_runtime` (which is `kggml::ggml` in the monolithic iOS
  layout). It is therefore part of the exported targets' `INTERFACE_COMPILE_DEFINITIONS`: everything that links
  `kggml::runtime` / `kggml::ggml` (the whisper, llama and diffusion native builds, their JNI bridges and tests)
  compiles with it automatically.
- `kggml-runtime-config.cmake` exposes `KGGML_GGML_MAX_NAME` and fails if the exported `kggml::runtime` target does
  not carry the definition; `:kggml-diffusion` refuses to configure against a runtime built with less than 128.
- The Kotlin/Native cinterop `.def` files only include the `kggml_*.h` C ABIs, never `ggml.h`, so they are not
  affected. Code that compiles against the installed / framework ggml headers **without** these CMake targets (for
  example an Xcode target including `GgmlRuntime.framework/Headers/ggml.h` directly) must pass
  `-DGGML_MAX_NAME=128` itself.
- `tests/test_abi.cpp` asserts the compile-time value, round-trips a 100-character tensor name through
  `ggml_set_name()` / `ggml_get_name()` of the shared library and checks that the library's `sizeof(ggml_tensor)`
  (`ggml_tensor_overhead()`) matches the consumer's.

## Presets

| Preset | Notes |
| --- | --- |
| `linux-x64`, `macos-arm64`, `windows-x64` | Host builds with tests into `<repo>/build/native`. Portable CPU flags: AVX2 on x86; the compiler default on Apple arm64 (Metal + Accelerate + BLAS) |
| `linux-arm64` | Host build with tests on an aarch64 Linux machine, `-march=armv8.2-a+dotprod+fp16` |
| `linux-arm64-cross` | The same, cross-compiled on x86_64 Linux into `<repo>/build/native-linux-aarch64` (`g++-aarch64-linux-gnu`; CTest runs under `qemu-aarch64` from `qemu-user`). `build-host.sh --target linux-aarch64` picks it |
| `windows-arm64` | Windows on ARM, built with LLVM clang for the MSVC ABI (ggml rejects `cl.exe` for ARM), no tests. Run [`scripts/build-windows-arm64.cmd`](scripts/build-windows-arm64.cmd), which sets up the MSVC arm64 environment |
| `android-arm64-v8a` | Every ggml CPU variant (ARMv8.0 ... ARMv9.2 + SME), the best one loaded at run time. Needs `ANDROID_NDK_HOME` |
| `android-x86_64` | One SSE4.2 baseline CPU module (the x86_64 Android ABI guarantees nothing higher) |
| `ios-device`, `ios-simulator-arm64`, `macos-framework` | Xcode generator, monolithic `GgmlRuntime.framework`, Metal (embedded library) + Accelerate. `macos-framework` is the macOS arm64 slice. The iOS slices build with `-mcpu=apple-a11` ([iOS CPU target](#ios-cpu-target)) |

Options: `KGGML_ENABLE_VULKAN` (OFF in every preset, and forced OFF when the Vulkan SDK or `glslc` is missing;
`build-host.sh --vulkan` turns it on for a host build. Published artifacts get Vulkan from the `kggml-runtime-vulkan`
add-on module instead),
`KGGML_ENABLE_METAL`, `KGGML_ENABLE_BLAS`, `KGGML_ENABLE_COREML` (a compile-time capability flag only),
`KGGML_ARM_ARCH`, `KGGML_ARM_I8MM` (OFF: there is no runtime CPU dispatch without `GGML_BACKEND_DL`, so `+i8mm`
would raise SIGILL on cores such as Cortex-A76 and Apple M1), `KGGML_X86_LEVEL`, `KGGML_RUNTIME_PORTABLE_CPU`
(OFF means `-march=native`), and `KGGML_CPU_BACKEND_DL` / `KGGML_CPU_ALL_VARIANTS` (ON on Android; see
[CPU backend variants](#cpu-backend-variants-android); `KGGML_ARM_ARCH` and `KGGML_ARM_I8MM` do not apply when every
variant is built).

### Windows: MSVC C++ runtime compatibility

Every MSVC build here (and in the whisper, llama and diffusion engines) defines
`_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR`. MSVC 19.40 (Visual Studio 2022 17.10) and later otherwise emit a `constexpr`
`std::mutex` constructor that needs `msvcp140.dll` 14.40 or newer. A host process that loads an older copy first,
such as a JVM that bundles its own `msvcp140.dll` (OpenJDK 22.0.1 ships 14.36), would then crash with an access
violation in `msvcp140.dll` on the first mutex use, during `KggmlRuntime.acquire()` (#65).

## Build and test

```bash
git submodule update --init --recursive

# Host build + tests (from the repo root)
kggml-runtime/native/scripts/build-host.sh            # --vulkan, --no-tests, --skip-ctest, --clean, --install <prefix>
ctest --test-dir build/native --output-on-failure

# The same steps with presets
cmake -S kggml-runtime/native --preset linux-x64
cmake --build build/native -j"$(nproc)"

# Android (stages jniLibs under build/native-android-jniLibs/<abi>/)
ANDROID_NDK_HOME=/path/to/ndk kggml-runtime/native/scripts/build-android.sh

# iOS + macOS arm64 (macOS + Xcode) → build/native-ios/GgmlRuntime.xcframework
kggml-runtime/native/scripts/build-ios-xcframework.sh   # --coreml to advertise the CoreML capability

# Gradle helpers (opt-in, not part of `check`)
./gradlew :kggml-runtime:buildNativeHost :kggml-runtime:nativeCtest
```

## Kotlin bindings

`com.donfuldauer.kggml.runtime.KggmlRuntime` (in `kggml-runtime/src/`) exposes the C ABI to Kotlin:
`acquire()` (ref-counted `RuntimeHandle`), `isInitialized()`, `backends()`, `availableBackends()`, `resolveBackend()`,
`recommendedThreadCount()`, `hardwareThreadCount()` and `info()`. Native status codes become typed
`InferenceException`s.

| Platform | Binding | Library loading |
| --- | --- | --- |
| Android | JNI (`jniMain`) | `System.loadLibrary("kggml_runtime_jni")` from the AAR's jniLibs |
| JVM Desktop | JNI (`jniMain`) | `-Dkggml.native.path=<dir>` (or `KGGML_NATIVE_PATH`), else extracted from the jar's `/kggml/native/<os>-<arch>/` (listed in `index.txt` in load order), else `java.library.path` |
| iOS, macOS (`appleMain`) | cinterop (`src/nativeInterop/cinterop/kggmlRuntime.def`) | Linked against the dynamic `GgmlRuntime.framework`; the app embeds `GgmlRuntime.xcframework` |

```bash
# JVM tests against build/native/lib, including C++ fault injection across JNI.
# Without -Pkggml.requireNative the native-backed cases are skipped when build/native is missing.
./gradlew :kggml-runtime:jvmTest -Pkggml.requireNative=true

# Package release (no test hooks) natives: host libs into the JVM jar, arm64-v8a + x86_64 into the AAR.
ANDROID_HOME=/path/to/sdk ./gradlew :kggml-runtime:assemble -Pkggml.bundleNative=true

# iOS (macOS): build the xcframework first; iOS test tasks are skipped until it exists.
kggml-runtime/native/scripts/build-ios-xcframework.sh && ./gradlew :kggml-runtime:iosSimulatorArm64Test
```

By default the JVM jar bundles only the host platform it was built on. `-Pkggml.extraJvmNativeResources=<dir>[,...]`
(with `bundleNative`) adds the `kggml/native/<platform>/` directories staged on other hosts, and
`-Pkggml.nativePlatform=<os>-<arch>` stages a cross-built runtime (`linux-aarch64`, `windows-aarch64`) instead of the
host's. The release workflow uses both to ship `linux-x86_64`, `linux-aarch64`, `windows-x86_64`, `windows-aarch64`
and `macos-aarch64` in one jar.

## Status codes

Codes `0..6` of `kggml_status` match `com.donfuldauer.kggml.core.NativeErrorCode`, so Kotlin can pass them
straight to `InferenceException.fromNativeError`. Runtime-only codes are `NOT_INITIALIZED = 100`,
`BUFFER_TOO_SMALL = 101` and `UNKNOWN = 102`. Kotlin turns these into `NativeFailureException` and keeps the
raw code. Every `extern "C"` entry point catches C++ exceptions and maps them as follows:

- `std::bad_alloc` → `OUT_OF_MEMORY`
- any other `std::exception` → `NATIVE_FAILURE`
- anything else → `UNKNOWN`

The message is stored thread-locally and is read with `kggml_runtime_last_error()`.
