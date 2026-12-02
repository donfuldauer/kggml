# Module kggml-whisper

Speech-to-text with `whisper.cpp`, dynamically linked against `kggml-runtime`: `WhisperEngine` transcribes PCM audio (native resampling and downmixing) and streams live audio through a ring-buffer VAD gate as a `Flow<TranscriptionEvent>`, with no temporary files.
