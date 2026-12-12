### New APIs

- **Microphone capture module `kggml-audio`** (#287, experimental): `MicrophoneCapture(MicrophoneConfig())` turns the
  device microphone into the `Flow<FloatArray>` that `WhisperEngine.transcribeStream` takes, on Android
  (`AudioRecord`), iOS and macOS (`AVAudioEngine`) and JVM desktops (`javax.sound.sampled`). Collecting `frames()`
  opens the microphone and cancelling releases it; `format()` reports the rate the device delivers. Audio is buffered
  on its own thread and, with the default `CaptureOverflow.FAIL`, never dropped silently, iOS audio session handling, interruptions and
  route changes are built in (`AppleAudioSession`), and failures are an `AudioCaptureException` with a `reason`. Add
  `implementation("com.donfuldauer:kggml-audio")`; no engine depends on it. Setup per platform:
  `kggml-audio/README.md`.
