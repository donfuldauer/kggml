# Module kggml-diffusion-tokenizer-qwen

Optional tokenizer add-on for `kggml-diffusion` (#450): the Qwen2 vocabulary (byte-level BPE merges) that Qwen-Image (+ Edit), Z-Image, Ovis-Image, FLUX.2 klein, HiDream-O1 and Anima need, as its own native data library (`libkggml_diffusion_vocab_qwen`), so apps for other model families do not ship it. Add it and call `QwenTokenizer.install()` once, before creating a `DiffusionEngine` for such a model. Experimental (`@ExperimentalKggmlApi`).
