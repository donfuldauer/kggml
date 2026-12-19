### New APIs

- **Progress and live segments for long Whisper transcriptions** (#409): `WhisperEngine.transcribeEvents(samples)` (`FloatArray` and `ShortArray`) returns a `Flow<TranscriptionEvent>` that emits the new `TranscriptionEvent.Progress(percent, processedMs)` and each `CommittedSegment` as soon as whisper.cpp finalizes it, then `Completed`; its segments equal `transcribe()`'s. Cancelling the collection stops the native decode promptly and keeps the segments already emitted. `transcribe(samples, …, onEvent)` reports the same events and still returns the full `TranscriptionResult`. Both are experimental (`@ExperimentalKggmlApi`) extension functions on `WhisperEngine` in `com.donfuldauer.kggml.whisper` (import `transcribeEvents` / `transcribe`). New C ABI function `kggml_whisper_transcribe_with_callbacks`.

### Upgrading

- `TranscriptionEvent` has a new subclass, `TranscriptionEvent.Progress` (#409), emitted only by the new offline APIs: `transcribeStream` never emits it, but an exhaustive `when` over `TranscriptionEvent` needs a branch for it (`else -> Unit`, or `is TranscriptionEvent.Progress` with `@OptIn(ExperimentalKggmlApi::class)`).
