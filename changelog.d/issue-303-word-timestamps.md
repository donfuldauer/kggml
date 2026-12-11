### New APIs

- **Whisper word timestamps** (#303, experimental): `TranscriptionOptions(timestamps = TimestampOptions())` fills
  `WhisperSegment.words` with each word's start and end time and its confidence (the new core type
  `TranscriptionWord`), for caption highlighting, karaoke-style playback or search in audio. `TimestampOptions(tokens =
  true)` also fills `WhisperSegment.tokens` (`WhisperToken`: id, text, times, probability and log probability), and
  `maxSegmentChars` / `splitOnWord` re-split long segments. Live streams carry the words on every
  `TranscriptionEvent.CommittedSegment` (new property `words`), in milliseconds from the start of the stream; partial
  hypotheses stay without timestamps. Words follow the spaces of the text; in Chinese, Japanese, Thai and other
  scripts written without spaces every token is a word (tokens that only together form a character count as one), and
  punctuation joins the word it belongs to. Without `timestamps` (the default) Whisper decodes exactly as before.
- **DTW token alignment** (#303, experimental): `WhisperEngineOptions(alignmentHeads = WhisperAlignmentHeads.AUTO)`
  (or a named model family) times tokens with whisper.cpp's dynamic time warping over the cross-attention alignment
  heads, which is more accurate than the default heuristic but turns flash attention off (about 2x slower on mobile
  CPUs). `AUTO` picks the heads from the model's header. A preset that does not fit the model throws
  `InvalidInputException` when the model loads, and `BackendConfig(useFlashAttention = true)` together with DTW throws
  `IllegalArgumentException`.

### Upgrading

- `TranscriptionEvent.CommittedSegment`, `WhisperSegment` and `WhisperEngineOptions` gained a defaulted last
  constructor parameter (#303); their earlier constructors and `copy` overloads stay binary compatible.
  `TranscriptionOptions`' constructor and `copy(...)` gained `timestamps` (source compatible; the 0.3.0 constructor
  stays binary compatible, but code compiled against a 0.4.0 snapshot that calls the decoding-options constructor or
  `copy` must be recompiled).
- C ABI: `kggml_whisper_transcribe_params` gained `token_timestamps`, `thold_pt`, `thold_ptsum`, `max_len` and
  `split_on_word`, and `kggml_whisper_context_params` gained `alignment_heads` (#303), which changes both structs'
  sizes: native code that calls the C API directly must fill them with the `*_default_params()` functions and rebuild.
  New: `kggml_whisper_get_segment_token_data()`, `kggml_whisper_state_get_segment_token_data()` and
  `kggml_whisper_get_alignment_heads()`.

### Fixes

- Whisper C API: the new-segment callback of `kggml_whisper_transcribe_with_state()` reports each segment's range
  itself rather than trusting whisper.cpp's count, which is not a count when DTW is on (#303).
