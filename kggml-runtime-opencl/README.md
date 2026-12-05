# `:kggml-runtime-opencl`

Optional **Android OpenCL add-on** for the shared Kggml runtime: ggml's OpenCL backend, with the matrix-multiply
kernels Qualcomm tuned for Adreno GPUs, packaged as `libggml-opencl.so` for `arm64-v8a` and `x86_64`.

```kotlin
// commonMain (or androidMain) of an app that already uses the BOM
implementation("com.donfuldauer:kggml-runtime-opencl")
```

Nothing to call. When `:kggml-runtime` loads, it finds `libggml-opencl.so` in the app and registers it
(`kggml_runtime_load_backend`). The module links the device vendor's `libOpenCL.so`, which the add-on's manifest
declares (`<uses-native-library android:name="libOpenCL.so" android:required="false"/>`, needed from Android 12 on).
`ComputeBackend.GPU_OPENCL` targets it. `AUTO` never picks it: whisper's and llama's `AUTO` is the CPU on Android
(#160, #245) and diffusion's never picks OpenCL (#238). `KggmlRuntimeOpenCL.isRegistered` /
`isAvailable` report the outcome.

| Situation | Result |
| --- | --- |
| Phone whose vendor ships OpenCL (Qualcomm Adreno) | OpenCL available; `GPU_OPENCL` uses it (`AUTO` stays on the CPU) |
| Phone without OpenCL (Pixel, many Mali / PowerVR devices), emulator | Module does not load; logcat warning (`kggml`); Vulkan (with `kggml-runtime-vulkan`) or the CPU |
| Android 8.x | Module not loaded (it needs API 28); CPU |
| JVM desktop, iOS | No-op |

The kernels ship as source (embedded, about 3 MB per ABI) and are compiled by the device's OpenCL driver on first use.
ggml's OpenCL backend is mostly exercised with LLMs; check diffusion on your target devices.

## How it is built

`native/` configures the runtime's pinned ggml with `GGML_BACKEND_DL=ON`, `GGML_CPU=OFF`, `GGML_OPENCL=ON` (embedded
kernels, Adreno kernels), so it builds only the OpenCL backend as a loadable module linking `libggml-base.so` (resolved
to `:kggml-runtime`'s copy at run time). OpenCL headers come from the pinned Khronos `OpenCL-Headers` submodule; the
pinned Khronos `OpenCL-ICD-Loader` is built only as the link-time `libOpenCL.so` and never packaged.

The build compiles a patched copy of ggml's `src/ggml-opencl/ggml-opencl.cpp` (the submodule stays untouched):
[`native/cmake/kggml-ggml-opencl-patch.cmake`](native/cmake/kggml-ggml-opencl-patch.cmake) makes the buffer-type
callbacks (`get_alignment`, `get_max_size`, `get_alloc_size`) and `supports_op` initialize the device's OpenCL context
on first use. Upstream reads it only after a backend exists, but the engines allocate model weights before they create
one, which crashed every model load on OpenCL (#156). The patch fails the configure step if a ggml bump changes those
functions, and `scripts/ci/verify-ggml-pin.sh` checks that it still applies to the pinned ggml. The same patch turns
upstream's informational to-do `#pragma message` in `supports_op` into a comment, so the module builds without warnings
(#197).

The patch also keeps an op the backend cannot run from aborting the app (#238). stable-diffusion.cpp computes each
graph on one backend without `ggml_backend_sched`, so nothing asked `supports_op`, and SD-Turbo's Q8_0 `GET_ROWS` hit
`GGML_ASSERT(false && "not implemented")` on an Adreno 730. `graph_compute` now checks every node it would run against
`supports_op` before enqueueing anything and returns `GGML_STATUS_FAILED` (the diffusion engine reports a failed
generation as `NativeFailureException`), a node `compute_forward` does not handle fails the graph the same way instead
of `GGML_ASSERT(ok)`, and every remaining `not implemented` abort first logs the node being computed:

```text
ggml_opencl: op not supported, graph not computed: op GET_ROWS, node '...', src0 q8_0, src1 i32, dst f32
```

The link-time ICD loader's `loader/linux/icd_linux_envvars.c` prints a `#pragma message` on Android because bionic has
no `secure_getenv`, so it falls back to `getenv`. That loader is never packaged (the device's own `libOpenCL.so` is
loaded at run time), so `native/CMakeLists.txt` silences `-W#pragma-messages` on that one file only (#197).

```bash
./kggml-runtime-opencl/native/scripts/build-android.sh arm64-v8a x86_64   # -> build/native-android-opencl-jniLibs
./scripts/ci/audit-gpu-addon.sh opencl arm64-v8a x86_64                   # dependencies, exports, 16 KB alignment
./gradlew :kggml-runtime-opencl:connectedAndroidDeviceTest -Pkggml.bundleNative=true -Pkggml.requireNative=true
```
