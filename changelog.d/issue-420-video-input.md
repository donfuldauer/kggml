### New APIs

- **Video input for vision-language models** (#420, experimental): `LlamaVideo.Frames(frames, fps)` passes the RGB
  frames of a video to `LlamaEngine.generate(prompt, media)` or `ChatMessage.media`, with the `kggml-llama-multimodal`
  add-on. The frames are sampled and timestamped as the model expects, and Qwen-VL and LFM3-VL models encode them in
  pairs at the token cost of one image. `LlamaEngine.supportsVideo` tells whether the loaded projector takes video. The
  app decodes the video itself: no codec is bundled.
- C ABI of the add-on: `kggml_llama_mtmd_tokenize_media()` takes `KGGML_LLAMA_MEDIA_VIDEO_RGB` items, whose data is a
  `kggml_llama_video` (#420).

### Upgrading

- `LlamaMedia` has a third kind, `LlamaVideo`: a `when` over a `LlamaMedia` without an `else` branch needs one for it
  (#420).
