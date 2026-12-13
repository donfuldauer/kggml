# Module kggml-diffusion-tokenizer-mistral

Optional tokenizer add-on for `kggml-diffusion` (#450): the Mistral vocabulary (BPE merges and vocab.json) that FLUX.2 and ERNIE-Image need, as its own native data library (`libkggml_diffusion_vocab_mistral`), so apps for other model families do not ship it. Add it and call `MistralTokenizer.install()` once, before creating a `DiffusionEngine` for such a model. Experimental (`@ExperimentalKggmlApi`).
