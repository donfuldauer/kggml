# Module kggml-audio

Optional pure-Kotlin microphone capture for Android, iOS, macOS and JVM desktops: `MicrophoneCapture.frames()` is a cold `Flow<FloatArray>` of float PCM chunks that plugs straight into `WhisperEngine.transcribeStream()`. Experimental (`@ExperimentalKggmlApi`).
