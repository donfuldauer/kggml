# Module kggml-diffusion-tokenizer-umt5

Optional tokenizer add-on for `kggml-diffusion` (#450): the UMT5 vocabulary (SentencePiece unigram tokenizer.json) that Wan 2.1 / 2.2 need, as its own native data library (`libkggml_diffusion_vocab_umt5`), so apps for other model families do not ship it. Add it and call `Umt5Tokenizer.install()` once, before creating a `DiffusionEngine` for such a model. Experimental (`@ExperimentalKggmlApi`).
