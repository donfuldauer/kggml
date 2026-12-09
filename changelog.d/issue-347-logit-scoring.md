### New APIs

- **Teacher-forced token scoring** (#347): `LlamaEngine.score(tokens, firstScored, topK, queries)` (experimental) evaluates a token sequence in one pass and returns, for every position from `firstScored` on, the log-probability of the token that follows, the `topK` most likely tokens with their log-probabilities, and the log-probabilities of any token ids you ask about (`TokenScores`). Use it to compute perplexity, compare two models' or backends' distributions (KL divergence), or rank candidate continuations without sampling. The scored tokens become the session, so a following `generate` whose prompt starts with them reuses their KV cache. Native: `kggml_llama_score()` in `kggml_llama.h`.

### Internal

- The on-device benchmark judges llama backends by the KL divergence of their next-token distribution from the CPU reference and the change in perplexity of the reference's tokens, with top-1 agreement kept as a floor for broken kernels (#347). A near-tie that flips the greedy token no longer reads like a wrong answer. `collect_results.py` and the device-profile aggregator apply the same rules, and reports from before this change keep the top-1 agreement rule.
