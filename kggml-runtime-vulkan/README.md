# `:kggml-runtime-vulkan`

Optional **GPU add-on** for the shared Kggml runtime: ggml's Vulkan backend, packaged as `libggml-vulkan.so` for
Android `arm64-v8a` and `x86_64`, and in the `-jvm` jar for desktop Linux and Windows `x86_64` (issue #92).

```kotlin
// commonMain (or androidMain) of an app that already uses the BOM
implementation("com.donfuldauer:kggml-runtime-vulkan")
```

Nothing to call. When `:kggml-runtime` loads, it looks for the module (Android: `libggml-vulkan.so` in the app; JVM:
`/kggml/native-addons/<platform>/ggml-vulkan/` in this jar, or the `kggml.native.addons.path` directory) and registers it
with ggml's backend registry (`kggml_runtime_load_backend`), so every engine sees the GPU: `ComputeBackend.GPU_VULKAN` targets it
and `AUTO` prefers it over the CPU on the desktop and, for diffusion, on Android (whisper's and llama's `AUTO` is the CPU on
Android).
`KggmlRuntimeVulkan.isRegistered` / `isAvailable` report the outcome.

| Situation | Result |
| --- | --- |
| Android 9+ device with a Vulkan 1.1+ GPU driver | Vulkan available; engines can run on the GPU |
| Android 8.x, or no usable driver | Module not loaded / no devices; a logcat warning (`kggml`), engines on the CPU |
| Emulator (software Vulkan) | Registered with 0 devices (ggml-vulkan ignores CPU Vulkan implementations); CPU |
| Imagination PowerVR GPU (Pixel 10 and later: Tensor G5+, some MediaTek phones) | Registered with 0 usable devices: the PowerVR driver runs ggml's shaders incorrectly and can hang, so `AUTO` and `GPU_VULKAN` use the CPU. Each excluded device is logged once (`kggml`), and engines report the exclusion as `backendFallbackReason`. Set the environment variable `KGGML_VULKAN_ALLOW_POWERVR=1` before the runtime loads to test a newer driver |
| JVM desktop Linux x86_64 with a Vulkan driver (Mesa, NVIDIA, AMD) | Vulkan available; engines can run on the GPU |
| JVM desktop Windows x64 with a GPU driver (NVIDIA, AMD, Intel; they install `vulkan-1.dll`) | Vulkan available; engines can run on the GPU |
| JVM desktop Linux / Windows without a Vulkan loader (`libvulkan.so.1` / `vulkan-1.dll`) or driver | Module not loaded / no devices; a warning (`System.Logger` `com.donfuldauer.kggml`), CPU |
| JVM desktop with a runtime built with `KGGML_ENABLE_VULKAN=ON` | The add-on is skipped (Vulkan is already linked in) |
| macOS, iOS; Linux / Windows on arm64 | No-op (Apple platforms use Metal; no arm64 desktop module yet) |

Why an add-on and not part of `kggml-runtime`: the Vulkan backend carries tens of MB of precompiled shaders per ABI and
initialises the device's Vulkan driver, which CPU-only and whisper-only apps should not pay for (the
`whisper-only-minimal` audit forbids it). See the README section "GPU backends: built in or add-on".

## How it is built

`native/` configures the runtime's pinned ggml with `GGML_BACKEND_DL=ON`, `GGML_CPU=OFF`, `GGML_VULKAN=ON`, so it builds
only the Vulkan backend as a loadable module that links `libggml-base.so` (resolved to `:kggml-runtime`'s copy at run
time; the libggml-base built here is never shipped). Vulkan and SPIR-V headers come from the pinned Khronos
`Vulkan-Headers` and `SPIRV-Headers` submodules (the NDK has no `vulkan.hpp` or `SPIRV-HeadersConfig.cmake`), the
loader is the device's `libvulkan.so` (linked against the NDK's API 28 stub, the first that exports Vulkan 1.1), and
shaders are compiled with the NDK's `glslc`.

The build compiles a patched copy of ggml's `src/ggml-vulkan/ggml-vulkan.cpp` (the submodule stays untouched):
[`native/cmake/kggml-ggml-vulkan-patch.cmake`](native/cmake/kggml-ggml-vulkan-patch.cmake) initializes Vulkan-Hpp's
dispatcher with the logical device right after ggml creates it (on Android always; on desktop only when the
instance-level lookup left `vkGetBufferDeviceAddress` null, since the dispatcher is shared by every GPU). Upstream loads
device functions through the instance only, which on Android returned a null `vkGetBufferDeviceAddress` and crashed the
first weight allocation on an Adreno 730 (#157). A device that still has no `vkGetBufferDeviceAddress` runs with buffer
device addresses turned off instead of calling null, and logs why (its Vulkan version, driver version and whether
`VK_KHR_buffer_device_address` is offered and enabled, #219). A compute pipeline whose compilation fails is released,
so a later request for it retries (and fails again) instead of waiting forever (#219). On the Adreno 730 (proprietary
driver 0615.98) ggml's quantized shaders fail to link (`createComputePipeline: ErrorUnknown`, #231): the
matrix-matrix ones at every tile size, with and without FP16 accumulation (`matmul_quant_f32[_f16acc]_aligned_0/1`,
Whisper), and the matrix-vector one (`mul_mat_vec_q8_0_f32_f32`, llama). Whisper and llama run a short warm-up at load
on every GPU backend, so such a pipeline fails the load with `BACKEND_UNAVAILABLE` instead of failing the first
transcription or generation; with backend fallback allowed (the default) and a next backend in
`ComputeBackend.fallback`, the engine then loads on the CPU, otherwise the load throws `BackendUnavailableException`.
Llama encoder-decoder models skip the warm-up (their decoder needs an encoder output first), so for them the failure
surfaces from the first generation instead. That device is also Vulkan 1.1, so it runs with buffer device addresses off (ggml
does not enable `VK_KHR_buffer_device_address`, #231). The patch fails the configure step if a ggml bump changes that
code, and `scripts/ci/verify-ggml-pin.sh` checks that it still applies to the pinned ggml. The patch also marks the
`add_narrow_n_cm1` lambda `[[maybe_unused]]`: it is only called when glslc supports cooperative matrices, which the
Android NDK's does not, and clang reported it as an unused variable (#197).

Desktop (Linux) uses the same pinned headers with the machine's Vulkan loader (`libvulkan-dev`) and `glslc` (the
`glslc` package, or the NDK's when `ANDROID_NDK_HOME` is set); the module links the runtime's `libggml-base.so.1` and the
user's `libvulkan.so.1`. Ggml ignores CPU-type Vulkan devices unless `GGML_VK_VISIBLE_DEVICES` selects one, which is how
CI tests the module on Mesa's lavapipe. It sets
`GGML_VK_DISABLE_COOPMAT=1` there, because lavapipe in Mesa 26 computes some
matrix sizes wrongly through cooperative matrices (mesa#16880, #568).

Windows x64 uses the same pinned headers with the Vulkan SDK's loader import library (`vulkan-1.lib`) and `glslc`:
`scripts/ci/setup/windows.ps1 -Vulkan` installs the pinned LunarG SDK (SHA-256 checked) when `VULKAN_SDK` does not
already point at one, and `native/scripts/build-windows-x64.cmd` (cmd, MSVC x64 developer prompt) builds and stages
`ggml-vulkan.dll`, which imports the runtime's `ggml-base.dll` and the user's `vulkan-1.dll`. Nothing from the SDK is
shipped. CI runners have the loader but no GPU or Vulkan driver, so CI checks that the module is built, found and
tried, and that `AUTO` falls back to the CPU (`-Pkggml.test.vulkanAddonExpect=fallback`); a run on a real GPU is in
`docs/MANUAL_VERIFICATION.md`. On a Windows machine with a GPU, use the default `device` expectation instead:

```bat
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\ci\setup\windows.ps1 -Vulkan
kggml-runtime-vulkan\native\scripts\build-windows-x64.cmd
bash scripts/ci/audit-gpu-addon.sh vulkan --desktop windows-x86_64
gradlew :kggml-runtime:jvmTest -Pkggml.requireNative=true -Pkggml.test.vulkanAddonDir=build/native-vulkan-jvm/kggml/native-addons/windows-x86_64/ggml-vulkan
```

```bash
./kggml-runtime-vulkan/native/scripts/build-host.sh                       # Linux -> build/native-vulkan-jvm
./scripts/ci/audit-gpu-addon.sh vulkan --desktop linux-x86_64
./gradlew :kggml-runtime:jvmTest -Pkggml.requireNative=true \
  -Pkggml.test.vulkanAddonDir=build/native-vulkan-jvm/kggml/native-addons/linux-x86_64/ggml-vulkan
./kggml-runtime-vulkan/native/scripts/build-android.sh arm64-v8a x86_64   # -> build/native-android-vulkan-jniLibs
./scripts/ci/audit-gpu-addon.sh vulkan arm64-v8a x86_64                       # dependencies, exports, 16 KB alignment
./gradlew :kggml-runtime-vulkan:connectedAndroidDeviceTest -Pkggml.bundleNative=true -Pkggml.requireNative=true
```

## Cooperative matrices

On a GPU that reports `KHR_coopmat` (ggml prints it as `matrix cores` when it finds the device), ggml multiplies
matrices with `VK_KHR_cooperative_matrix`. Kggml leaves this on.

CI turns that off on lavapipe ("How it is built"): llvmpipe treats a subgroup barrier as a barrier of the whole
workgroup and drops the subgroups that still have work when the first one finishes, so rows of a result that does not
fill whole 8x8 tiles stay unwritten ([mesa#16880](https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16880)). The bug
is in that software driver, not in ggml's shaders. Remove `GGML_VK_DISABLE_COOPMAT` from the lavapipe step of `ci.yml`,
the note in "How it is built" and the entry in `docs/KNOWN_LIMITATIONS.md` once the runner's Mesa has a fix and the
`MUL_MAT` part of the check below passes on lavapipe (`GGML_VK_VISIBLE_DEVICES=0`) with cooperative matrices on.

**Checking a real GPU:** ggml's own test compares the GPU with the CPU. In a checkout with its submodules, with a Vulkan
driver, the Vulkan loader's development files, `glslc` and the SPIR-V headers installed (Debian / Ubuntu:
`libvulkan-dev glslc spirv-headers`; Windows: the Vulkan SDK):

```bash
cmake -S kggml-runtime/native/third_party/ggml -B build/ggml-vulkan-ops -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_BUILD_TESTS=ON -DGGML_BUILD_EXAMPLES=OFF
cmake --build build/ggml-vulkan-ops --target test-backend-ops
export GGML_VK_DISABLE_COOPMAT2=1   # NVIDIA: use the KHR path, as builds whose glslc lacks NV_cooperative_matrix2 do
build/ggml-vulkan-ops/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT
GGML_VK_DISABLE_COOPMAT=1 build/ggml-vulkan-ops/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT
```

`Vulkan0` is the GPU that ggml lists as `ggml_vulkan: 0 = ...`; with several GPUs, test another one with `-b VulkanN`. The
check counts only if all of this holds:

- The line of the tested GPU says `matrix cores: KHR_coopmat` in the first run and `matrix cores: none` in the second.
- The first run does not print `No suitable matrix core mode found. Disabling matrix cores.`
- Each of the three operations has cases that end with `OK` in both runs. Unsupported cases are only skipped, so a run
  can pass without having tested an operation.

Both runs must end without a `FAIL`. A case that fails only in the first run is a cooperative-matrix fault on that GPU
and driver: open an issue with the case, the GPU, the driver version and the GPU's `ggml_vulkan:` line.
