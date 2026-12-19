### Internal

- **One PCM converter for every speech engine** (#402): the native resampler and downmixer moved from `libkggml_whisper`
  into `libkggml_runtime` as the `kggml_pcm_*` C functions (`kggml_pcm.h`), so Whisper and the upcoming
  Moonshine engine share one copy. `WhisperEngine`, its Kotlin API and the `kggml_whisper_pcm_*` /
  `kggml_whisper_resampler_*` C functions behave as before (they forward to the runtime), and `libkggml_whisper`
  shrinks by the converter's size.
