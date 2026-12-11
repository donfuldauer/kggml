# Module kggml-whisper

Speech-to-text with `whisper.cpp`, dynamically linked against `kggml-runtime`: `WhisperEngine` transcribes PCM audio (native resampling and downmixing) and streams live audio through a ring-buffer VAD gate as a `Flow<TranscriptionEvent>`, with no temporary files.

Timestamps: every segment has start and end times. With `TranscriptionOptions.timestamps` (experimental), segments and streamed `CommittedSegment`s also carry their words (`TranscriptionWord`: text, times, confidence), and one-shot `WhisperSegment`s on request their tokens (`WhisperToken`), timed by whisper.cpp's timestamp-token heuristic or, for an engine loaded with `WhisperEngineOptions.alignmentHeads`, by DTW over the model's cross-attention alignment heads (more accurate, with flash attention off).
