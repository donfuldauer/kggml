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

The patch also turns off two Adreno matrix-multiply kernels that give wrong results (#343):
`kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img` and `kernel_mul_mat_f16_f32_l4_x8_gqa4_img`, used for single-token decode
attention (KQ) with head dim 128 and a GQA ratio of 4 or 8 (Llama 3.1 8B, Mistral 7B and similar, with flash
attention off). On an Adreno 730, ggml's `test-backend-ops` fails `MUL_MAT` f16/bf16 with `k=128, n=1, nr=4/8` with
an error of about 1.0. Those products now take the backend's generic matrix-multiply path. Setting
`GGML_OPENCL_MM_KQ_GQA_R4_IMG` / `GGML_OPENCL_MM_KQ_GQA_IMG` to `1` in the process environment before the first
OpenCL graph runs turns them back on (upstream's default); ggml reads each variable once per process.

All engines share one OpenCL context per device, with one set of kernel arguments and scratch buffers. The patch
therefore runs one tensor transfer or graph at a time for the whole process, whichever engine asks (#317), and holds the
same lock while the context is created, kernels are compiled and a backend is created or freed (#564). The configure step
also fails if a ggml bump adds a backend callback, so that it is checked for shared state first. The runtime's CTest
suite runs the patched backend from several threads on a stub OpenCL library
(`kggml-runtime/native/tests/opencl/`), also with ThreadSanitizer. What this means for apps is in
[Known limitations](../docs/KNOWN_LIMITATIONS.md).

### Manual check: engines of different modules on OpenCL

Needs an Adreno phone and an app with `kggml-whisper`, `kggml-llama` and this add-on (#564).

1. Create a `WhisperEngine` and a `LlamaEngine` with `BackendConfig(backend = ComputeBackend.GPU_OPENCL)` from two
   coroutines at the same time, right after the app starts, so that both race for the first use of the device. Both must
   load, and `activeBackend` must be `GPU_OPENCL` for each.
2. Transcribe a clip of about 30 seconds in a loop while the other engine generates 200 tokens greedily. The transcript
   and the reply must equal the ones each engine gives alone (a near-tie may flip a token).
3. Close and create one engine ten times while the other keeps running. No crash, and the output stays the same.

### Manual check: the KQ GQA kernels on an Adreno phone

Needs an Adreno phone (Galaxy S22+, Adreno 730, or newer), `adb` and the Android NDK (#343).

1. Build the add-on: `./kggml-runtime-opencl/native/scripts/build-android.sh arm64-v8a`.
2. In a scratch copy of the pinned ggml (`kggml-runtime/native/third_party/ggml`, never the submodule itself), add the
   report's cases to `make_test_cases_eval()` in `tests/test-backend-ops.cpp`: `test_mul_mat(type_a, GGML_TYPE_F32,
   256, 1, 128, {8, 1}, {nr, 1})` for `type_a` in `GGML_TYPE_F16`, `GGML_TYPE_BF16` and `nr` in 4, 8.
3. Configure that copy for `arm64-v8a` with the NDK's `android.toolchain.cmake` (`ANDROID_PLATFORM=android-28`),
   `GGML_BACKEND_DL=ON`, `GGML_BUILD_TESTS=ON`, `GGML_OPENCL=OFF`, and build `test-backend-ops`.
4. Push `test-backend-ops`, that build's `libggml.so`, `libggml-base.so` and `libggml-cpu*.so`, the NDK's
   `libc++_shared.so` (`toolchains/llvm/prebuilt/<host>/sysroot/usr/lib/aarch64-linux-android/`; the add-on is built
   with `ANDROID_STL=c++_shared`), and the add-on's
   `build/native-android-opencl-jniLibs/arm64-v8a/libggml-opencl.so` into one directory under `/data/local/tmp`, then
   run `adb shell "cd /data/local/tmp/<dir> && LD_LIBRARY_PATH=. ./test-backend-ops -o MUL_MAT -b GPUOpenCL"` (the
   OpenCL backend's name: `test-backend-ops` lists them when `-b` matches none).
5. Pass: no `k=128, n=1, nr=4` or `nr=8` case fails. Run it once more with both kernels turned on, the variables set
   inside the device command (in front of `adb shell` they would reach only the host's `adb`):
   `adb shell "cd /data/local/tmp/<dir> && GGML_OPENCL_MM_KQ_GQA_IMG=1 GGML_OPENCL_MM_KQ_GQA_R4_IMG=1
   LD_LIBRARY_PATH=. ./test-backend-ops -o MUL_MAT -b GPUOpenCL"`. Those cases fail again while upstream's kernels
   are broken. Record both summaries in #343.

The link-time ICD loader's `loader/linux/icd_linux_envvars.c` prints a `#pragma message` on Android because bionic has
no `secure_getenv`, so it falls back to `getenv`. That loader is never packaged (the device's own `libOpenCL.so` is
loaded at run time), so `native/CMakeLists.txt` silences `-W#pragma-messages` on that one file only (#197).

```bash
./kggml-runtime-opencl/native/scripts/build-android.sh arm64-v8a x86_64   # -> build/native-android-opencl-jniLibs
./scripts/ci/audit-gpu-addon.sh opencl arm64-v8a x86_64                   # dependencies, exports, 16 KB alignment
./gradlew :kggml-runtime-opencl:connectedAndroidDeviceTest -Pkggml.bundleNative=true -Pkggml.requireNative=true
```
