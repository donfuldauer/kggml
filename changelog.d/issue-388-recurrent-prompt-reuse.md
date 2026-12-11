### Fixes

- **Prompt-cache reuse on recurrent and hybrid models** (#388): with the default `GenerationOptions.reusePromptCache = true`, a `generate` or `chat` on a recurrent or hybrid model (Mamba, RWKV, Jamba, Qwen3.5, ...) whose prompt diverged from the session before its end failed with `InvalidInputException` ("partial sequence removal is not supported by this model's memory"). The engine now clears the session and evaluates the whole prompt instead; a prompt that extends the session still reuses it.
