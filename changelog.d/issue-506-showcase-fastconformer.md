### Internal

- **FastConformer models in the showcase** (#506): the showcase's Model Manager offers NVIDIA's Nemotron 3.5 ASR
  streaming and Parakeet TDT v3 (with its CC BY 4.0 attribution), and its Whisper screen installs
  `kggml-transcribe-fastconformer` (`FastConformer.install()`) to dictate and transcribe with them, with a stream chunk
  size picker for Nemotron 3.5 (`TranscribeEngineOptions.streamChunkMs`).
