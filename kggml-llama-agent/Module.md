# Module kggml-llama-agent

Optional agent add-on for `kggml-llama` (#407): llama.cpp's chat layer (the renderer and reply parser llama-server uses) as a separate native library. Add it and call `LlamaAgent.install()` once to split a model's reasoning from its answer with `LlamaEngine.chatEvents` (`ChatReasoning.PARSE` / `HIDE`); apps that do not parse reasoning leave it out. Experimental (`@ExperimentalKggmlApi`).
