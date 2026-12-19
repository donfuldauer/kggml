# Module kggml-transcribe

Streaming speech-to-text with [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) on the shared `kggml-runtime` ggml: `TranscribeEngine` runs Moonshine streaming models (MIT), committing text as it becomes stable, and implements the engine-neutral `SpeechToTextEngine` of `kggml-core-api`. Experimental.
