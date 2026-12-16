### New APIs

- **Audio input for audio-language models** (#297, experimental): with the `kggml-llama-multimodal` add-on and a
  projector that has an audio encoder (Qwen2-Audio, Qwen2.5-Omni, Ultravox, Voxtral, Gemma 4, Granite Speech, ...),
  `LlamaEngine.generate(prompt, media, options)` / `generateText(prompt, media, options)` and `ChatMessage.user(content,
  media)` take `LlamaAudio` clips, alone or mixed with images (`LlamaMedia`, in marker order). `LlamaAudio.Pcm` /
  `Pcm16` take interleaved float / 16-bit PCM at any rate and channel count, `LlamaAudio.Encoded` WAV / MP3 / FLAC
  bytes; each clip is converted to the projector's mono rate in memory (no temporary files). `supportsAudio` and
  `audioSampleRate` report what the loaded projector accepts. Every started 30 s of audio costs one encoder pass and
  its tokens; cancellation is checked between 30 s chunks.
- C ABI of the add-on: `kggml_llama_media` and `kggml_llama_mtmd_tokenize_media()` take images and audio clips
  (float / 16-bit PCM or encoded) in one call (#297).

### Fixes

- Audio bytes (WAV / MP3 / FLAC) passed as a `LlamaImage.Encoded` are rejected with `InvalidInputException` naming
  `LlamaAudio.Encoded`, instead of reaching libmtmd as an undocumented audio chunk (#297). Audio sent to a projector
  whose audio input is stream-only or a speech-output voice reference can no longer reach a libmtmd assertion that
  aborted the process: such projectors report `supportsAudio == false` and the clip is rejected first.

### Upgrading

- `ChatMessage.images` is now `ChatMessage.media: List<LlamaMedia>` and `ChatMessage.user(content, images)` is
  `ChatMessage.user(content, media)` (#297, experimental API): a `List<LlamaImage>` still fits, but code that reads
  `message.images` or passes `images = ...` by name must use `media`. `LlamaImage` now implements `LlamaMedia`.
- The multimodal add-on's internal SPI (`@InternalKggmlApi`) changed: `LlamaMultimodalImage` is replaced by
  `LlamaMultimodalMedia`, `LlamaMultimodalBridge.tokenize` takes `media`, and `LlamaMultimodalChunksInfo.images` is
  `media` (#297). It is not public API; apps are not affected.
- The third output of the add-on's `kggml_llama_mtmd_chunks_info()` now counts media chunks (images and audio), and
  `kggml_llama_mtmd_get_caps()` reports `audio = 1` only for projectors whose audio input works in regular prompts
  (#297).
