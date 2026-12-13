# Module kggml-diffusion-tokenizer-t5

Optional tokenizer add-on for `kggml-diffusion` (#450): the T5 vocabulary (SentencePiece unigram tokenizer.json) that SD3 / 3.5, FLUX.1, Chroma and Anima need, as its own native data library (`libkggml_diffusion_vocab_t5`), so apps for other model families do not ship it. Add it and call `T5Tokenizer.install()` once, before creating a `DiffusionEngine` for such a model. Experimental (`@ExperimentalKggmlApi`).
