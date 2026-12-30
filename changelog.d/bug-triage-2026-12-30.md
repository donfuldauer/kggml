### New APIs

- **`FileSink.sync()`** (#539, experimental, `:kggml-model-manager`): waits until a file's bytes are on the storage device. The built-in file systems implement it; a custom `ModelFileSystem` on real storage should override it, since the default only flushes.

### Fixes

- **Model paths with non-ASCII characters on Windows** (#524): Whisper, Silero VAD, multimodal projector, image generation, LoRA and upscaler files now load from paths such as `D:\modèles` whatever the system's code page is.
- **The first error of a failed engine load stays visible on the desktop** (#525): creating an engine again after its native libraries were loaded only partly continues with the missing ones and reports why they fail. On Windows it failed with an `AccessDeniedException` about a library already in use.
- **Extracted native libraries no longer pile up in the temporary directory** (#526): the desktop runtime deletes the directories left behind by processes that have ended, which on Windows was every run. Directories left by Kggml 0.6 and older (`kggml-*native-*`, `kggml-addon-*` in `%TEMP%`) are not touched and can be deleted by hand.
- **Stereo microphones on iOS and macOS** (#527, `:kggml-audio`): stereo input captured as mono is the mix of both channels instead of the first one only.
- **Several microphone captures on iOS** (#528, `:kggml-audio`): ending one `MicrophoneCapture` no longer deactivates the audio session the others still use.
- **Microphone capture recovers from audio system changes** (#529, #530, `:kggml-audio`): on iOS a capture continues after the system's media services were reset and when a new route needs a moment to become ready, and on iOS and macOS a route change during start or stop can no longer deadlock.
- **Downloads on Apple platforms are streamed** (#532, `:kggml-model-manager`): `NSURLSessionHttpTransport` holds a few megabytes of a response at most, also when a server ignores `Range` and sends the whole file, on every supported OS version.
- **Read errors are not the end of a file** (#533, `:kggml-model-manager`): on Apple platforms a failed read of a model file throws `ModelFileSystemException`, and `Sha256` never returns the hash of only a part of a file.
- **No incomplete model after a power loss** (#539, `:kggml-model-manager`): a download's bytes are on the storage device before the file gets its final name. If the power fails before the new name is stored, the `.part` file is still there and the download resumes from it.
- **NUL characters in multimodal prompts** (#535, `kggml-llama`): a prompt with media that contains a NUL character fails with `InvalidInputException` on every platform. On Apple platforms the text after it was dropped silently.
- **Silero VAD follow-ups** (#467, `kggml-whisper`): a stream keeps its voice detector when the engine reloads its model, so the VAD file may be gone by then, and in the C ABI a detection retried after `BUFFER_TOO_SMALL` honours an abort and never returns the regions of earlier audio.

### Internal

- A nightly job that hits its time limit is reported like a failed one (#536), a release can be finished by re-running its failed jobs after the upload to Maven Central (#537), and `wait-pr-checks.sh` counts the old path of a renamed file (#538).
