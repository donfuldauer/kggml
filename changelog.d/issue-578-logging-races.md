### Fixes

- **Data races between concurrent model loads** (#578): loading several Whisper models at the same time no longer writes ggml's process-wide logger from every load, which also replaced a logger another engine had installed (`kggml-whisper`). The threads that load a diffusion model no longer share one buffer for their log messages, which could garble them (`kggml-diffusion`).
