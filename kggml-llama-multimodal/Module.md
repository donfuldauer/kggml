# Module kggml-llama-multimodal

Optional multimodal add-on for `kggml-llama` (#450): libmtmd, the projector runtime of llama.cpp, as a separate native library. Add it and call `LlamaMultimodal.install()` once to use `LlamaEngineOptions.projectorPath` and image prompts; text-only apps leave it out and ship about 2.3 MB less native code per Android ABI. `SpeechSynthesizer` speaks text with Kokoro or Pocket TTS models, without a `LlamaEngine` and without `install()`. Experimental (`@ExperimentalKggmlApi`).
