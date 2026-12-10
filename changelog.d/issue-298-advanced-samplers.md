### New APIs

- **The rest of llama.cpp's sampler chain** (#298, experimental): `GenerationOptions(sampler = SamplerOptions(...))`
  adds presence and frequency penalties, a logit bias (`Float.NEGATIVE_INFINITY` bans a token), DRY (`DryOptions`),
  XTC (`XtcOptions`), locally typical sampling, top-n-sigma, dynamic temperature and mirostat v1 / v2 (`Mirostat`).
  Every option defaults to off, so existing `GenerationOptions` sample exactly the same tokens; the chain order per
  mode is in the `kggml-llama` README ("Sampling").
- **Token log-probabilities** (#298, experimental): with `SamplerOptions(topLogprobs = n)`, every
  `TokenEvent.Token` carries `logprobs: TokenLogprobs` (the token's log-probability and its `n` most likely
  `TokenAlternative`s, under the model's raw distribution) and `GenerationResult.logprobs` collects them, aligned with
  `tokens`.

### Fixes

- A very large `GenerationOptions.repeatLastN` no longer makes llama.cpp allocate the whole window up front: the
  repetition (and DRY) window is capped at 1,048,576 tokens (#298).

### Upgrading

- `GenerationOptions.repeatLastN` values above 1,048,576 now act as 1,048,576 (#298): the repetition history never
  grows past that many tokens.
- `GenerationOptions.repeatPenalty` values below 0.01 now act as 0.01 (#298): smaller ones made repeated tokens'
  logits too large for llama.cpp's sorting, which could drop the token they meant to favour.
