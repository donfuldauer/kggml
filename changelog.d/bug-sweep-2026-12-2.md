### Fixes

- **No more silently truncated paths**: a model path, LoRA adapter, draft model or projector path, or GBNF grammar that
  contains a NUL character (U+0000) is rejected instead of being cut short at the NUL, which loaded the file the prefix
  names or ignored the rest of the grammar. `LlamaEngine`, `LlamaLoraAdapter`, `LlamaDraftModel`, `LlamaEngineOptions`,
  `LlamaGrammar.gbnf` and `DiffusionModelFiles` (every path; also the `DiffusionEngine(modelPath)` factory) throw
  `IllegalArgumentException`; `WhisperEngine` throws `InvalidInputException` on every platform, as the JVM and Android
  already did (on iOS and macOS the prefix was loaded).
- Model downloads: transport error messages (JVM, Android, iOS and macOS) no longer contain a URL's query or user info,
  including those of a malformed URL or of a scheme-relative redirect `Location`, so a presigned redirect's signature
  (for example `X-Amz-Signature`) or a password does not end up in logs.
- `HuggingFaceResolver`: a cached sidecar of a pinned reference that names another commit than the pinned one is
  ignored and resolved again, as other mismatched sidecars already were.
- `HuggingFaceResolver` follows the Hub tree listing's next page wherever `rel="next"` appears in the `Link` header
  (after other parameters, or in a list such as `rel="prev next"`), and no longer takes `rel="nextfoo"`, or a link
  with an `anchor` (about another resource), for it.
- `ModelCache`: a model downloaded again after its last `touch` ranks by its new modification time, so the fresh copy
  is no longer the first to be evicted. `ModelCacheEntry.lastAccessMillis` is the later of the two; a modification
  time unchanged since the touch (even one in the future) never overrides it.
- `GgufModelHeader.parse` rejects a header that names a tensor twice with `ModelFormatException` instead of counting it
  twice in the parameter count and the RAM estimate.
- `DiffusionEngine`: a model or component path that is a directory fails with `ModelLoadException` "… is a directory"
  instead of "… is empty".
- Android: when the best ggml CPU backend variant for the device cannot be registered, the runtime falls back to the
  next best supported one instead of failing to initialise.
- iOS / macOS / Android: the CPU backend variant name returned by the runtime stays valid for the life of the process,
  as documented, even when it was read before the variant was chosen.
- JVM: retrying after a failed load of the bundled native runtime never loads a second copy of ggml into the process.
- `MicrophoneCapture` (JVM, Android): a platform `Error` while opening or reading the microphone (for example
  `NoClassDefFoundError` or `UnsatisfiedLinkError`) ends `frames()` with `AudioCaptureException` as documented, instead
  of the raw `Error`.

### Upgrading

- `LlamaGrammar.jsonSchema` rejects more schemas it could not enforce, with `InvalidInputException`, instead of
  silently accepting documents they forbid: `allOf` next to `anyOf`, `oneOf`, `enum` or `const` (an `allOf` next to
  `$ref` is now merged instead of dropped); the keywords `minProperties`, `maxProperties`, `propertyNames`,
  `dependentRequired`, `dependencies`, `unevaluatedProperties`, `uniqueItems`, `contains`, `minContains`, `maxContains`
  and `unevaluatedItems` (`uniqueItems: false` and `minProperties: 0` are still accepted); a property that two `allOf`
  components define differently; and `additionalProperties: false` in an `allOf` component (or in the schema holding
  the `allOf`) that does not itself declare every property of the merged object. A `$ref` inside `allOf` must be
  local (`#/...`), as everywhere else in the schema.
- `VadConfig` rejects configurations in which `preRollMs`, `minSpeechMs` rounded up to whole detector frames and one
  more frame do not fit in `maxTurnMs`. They were accepted before, but every turn was force-split (`MAX_LENGTH`) at its
  onset.
