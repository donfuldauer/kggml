# Spike #401 prototype: transcribe.cpp Moonshine streaming on `:kggml-runtime`'s ggml

Throwaway proof of concept for `docs/spikes/STT_ENGINES.md` (issue #401). **Never merged.** It compiles
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) v0.6.0 (`fcdf11ce`, MIT) `src/` for one family
(`moonshine_streaming`) against the ggml that `:kggml-runtime` ships, never transcribe.cpp's vendored `ggml/`, and
times it on `jfk.wav`.

- `CMakeLists.txt`: compiles the shared scaffolding of `src/` plus `src/arch/<family>/` for each family in
  `KGGML_TRANSCRIBE_FAMILIES`, links `ggml::ggml` / `ggml::ggml-base` from the runtime's CMake package.
- `cmake/kggml-transcribe-patch.cmake`: configure-time copies of `src/transcribe.cpp` (drops the two uses of
  transcribe.cpp's ggml patches 0002 / 0006) and `src/transcribe-arch.cpp` (registry of the compiled families only).
- `src/kggml_transcribe_stubs.cpp`: the legacy `.bin` loaders of the `whisper` and `silero_vad` families, which
  `src/transcribe.cpp` calls directly, return `TRANSCRIBE_ERR_NOT_IMPLEMENTED`.
- `src/spike_main.cpp`: offline `transcribe_run` and `transcribe_stream_*` fed in fixed chunks; prints `KGGML_SPIKE`
  lines.

## Linux (x86_64)

```bash
git clone https://github.com/handy-computer/transcribe.cpp /tmp/transcribe.cpp
git -C /tmp/transcribe.cpp checkout fcdf11ce
./kggml-runtime/native/scripts/build-host.sh --no-tests --install build/native-install
cmake -S spikes/transcribe-moonshine -B build/spike-moonshine -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTRANSCRIBE_SOURCE_DIR=/tmp/transcribe.cpp -DCMAKE_PREFIX_PATH="$PWD/build/native-install"
cmake --build build/spike-moonshine
curl -LO https://huggingface.co/handy-computer/moonshine-streaming-tiny-gguf/resolve/main/moonshine-streaming-tiny-Q8_0.gguf
build/spike-moonshine/kggml-transcribe-spike moonshine-streaming-tiny-Q8_0.gguf \
  kggml-whisper/native/third_party/whisper.cpp/samples/jfk.wav 4 5 100 -1
```

## Android NDK (arm64-v8a, x86_64)

```bash
./kggml-runtime/native/scripts/build-android.sh arm64-v8a
cmake --install build/native-android-arm64-v8a --prefix build/native-install-android-arm64-v8a
cmake -S spikes/transcribe-moonshine -B build/spike-moonshine-android-arm64-v8a -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared \
  -DTRANSCRIBE_SOURCE_DIR=/tmp/transcribe.cpp \
  -DCMAKE_PREFIX_PATH="$PWD/build/native-install-android-arm64-v8a" -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH
cmake --build build/spike-moonshine-android-arm64-v8a
```
