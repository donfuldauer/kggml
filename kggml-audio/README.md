# `:kggml-audio`

Optional, pure-Kotlin microphone capture for Android, iOS, macOS (Kotlin/Native) and JVM desktops.
`MicrophoneCapture.frames()` is a cold `Flow<FloatArray>` of float PCM chunks that plugs straight into
`WhisperEngine.transcribeStream()`. The module has no native code and depends only on `:kggml-core-api` (for the
`@ExperimentalKggmlApi` marker) and `kotlinx-coroutines`; no engine depends on it.

The whole module is **experimental API** (`@ExperimentalKggmlApi`, README "Versioning and API stability"): opt in
with `@OptIn(ExperimentalKggmlApi::class)`.

```kotlin
val mic = MicrophoneCapture() // 16 kHz mono, 100 ms chunks
val format = mic.format()
engine.transcribeStream(mic.frames(), sampleRate = format.sampleRate, channels = format.channels).collect { … }
```

## Behaviour

| | |
| --- | --- |
| Samples | 32-bit float in `[-1, 1]`, interleaved when `channels == 2`. Every chunk is a new array the collector may keep. |
| Chunks | `MicrophoneConfig.chunkMs` of audio each (`10..1_000`, default `100`), always complete. |
| Format | The configured one (default 16 kHz mono) when the device supports it, else a fixed fallback: 48 kHz on Android; 48 kHz then 44.1 kHz (mono, then stereo) on the JVM. `format()` reports the result without opening the microphone, and fails with `UNSUPPORTED_FORMAT` / `UNAVAILABLE` when nothing is supported: pass it to `transcribeStream`, which resamples natively. Collections after a `format()` call deliver exactly that format, or fail with `UNSUPPORTED_FORMAT` when the input device changed meanwhile (call `format()` again). iOS and macOS always deliver the configured format (`AVAudioConverter`). The library never resamples in Kotlin. |
| Lifecycle | Collecting opens the device; cancelling the collection (or `take(n)`, `first()`) stops and releases it before the collection completes, without waiting for a pending read. Collecting again reopens it. One collection at a time per instance (a second, concurrent one fails with `ALREADY_CAPTURING`); separate instances may capture at the same time where the platform allows it. `MicrophoneCapture` holds nothing between collections, so it is not `AutoCloseable`. |
| Buffering | The device is read on its own thread (an I/O thread on Android and the JVM, the tap callback on Apple platforms) into a buffer of `bufferChunks` chunks (default 50: 5 s). When it is full, `CaptureOverflow.FAIL` (default) ends the flow with `OVERFLOW` after the buffered chunks; `DROP_OLDEST` drops the oldest chunk instead (level meters). Back-pressure anywhere downstream fills it: a stalled collector, or `transcribeStream` suspending its input while decoding falls behind (its own 30 s buffer full). |
| Errors | `AudioCaptureException(reason)`, a plain `Exception`: `PERMISSION_DENIED`, `UNAVAILABLE`, `UNSUPPORTED_FORMAT`, `INTERRUPTED`, `DEVICE_LOST`, `OVERFLOW`, `ALREADY_CAPTURING`, `PLATFORM_ERROR` (with the platform exception as `cause`). Through `transcribeStream` it reaches the collector unchanged. |

## Platform setup

The library never requests a permission and adds none to your app's manifest or `Info.plist`: an SDK must not add a
dangerous permission to every app that links it. Request it before collecting `frames()`.

### Android

- Declare `<uses-permission android:name="android.permission.RECORD_AUDIO" />` and request it at run time.
- Capture uses `AudioRecord` with the `VOICE_RECOGNITION` source (tuned for speech recognition: no call-style
  processing) and `ENCODING_PCM_FLOAT`, at the configured rate when `AudioRecord.getMinBufferSize` accepts it and 48 kHz
  otherwise.
- Without the permission the platform either throws (`PERMISSION_DENIED`) or hands out an uninitialized recorder
  (`UNAVAILABLE`, whose message names both causes: the permission, or another app holding the microphone). Android
  silences concurrent capture by a second app rather than failing it.
- In the background, capture needs a foreground service of type `microphone` (`android:foregroundServiceType="microphone"`
  and the `FOREGROUND_SERVICE_MICROPHONE` permission on Android 14+), started while the app is visible.
- A read error (the audio server restarted, the device went away) ends the flow with `DEVICE_LOST`.

### iOS

- Add `NSMicrophoneUsageDescription` to `Info.plist` and request record permission (`AVAudioApplication.requestRecordPermission`
  on iOS 17+, `AVAudioSession.requestRecordPermission` before) before collecting: a `denied` or not yet requested
  permission fails with `PERMISSION_DENIED` without touching the audio session.
- `MicrophoneConfig.appleSession` decides who owns the `AVAudioSession`:
  - `RECORD` (default): category `record`, mode `measurement`, option `duckOthers` (Apple's setup for speech
    recognition). Activated when capture starts; deactivated with `notifyOthersOnDeactivation` when the last
    running capture ends.
  - `PLAY_AND_RECORD`: category `playAndRecord`, mode `default`, options `defaultToSpeaker`, `allowBluetooth` (HFP) and
    `duckOthers`, for apps that also play audio while capturing. Activated and deactivated the same way.
  - `UNMANAGED`: the library never touches the session; configure and activate a record-capable category yourself.
    Use it when the app keeps playing audio after a capture ends: an app has one session, so deactivating it would stop
    that playback too.
- An interruption (a phone call, Siri, an alarm) ends the flow with `INTERRUPTED`. There is no automatic resume, so a
  gap is never hidden: collect again once the interruption has ended.
- A route change (speaker, headset, AirPods / Bluetooth HFP at 16 or 8 kHz) rebuilds the input tap and converter for
  the new hardware format without interrupting the flow, which keeps delivering the configured format. While no input
  is usable (a headset that is still connecting), the restart is repeated for about 3 seconds; then the flow ends with
  `DEVICE_LOST`, or with `UNAVAILABLE` when there is an input but the audio engine does not start.
- When iOS restarts its media services, the session is activated again (unless `UNMANAGED`) and capture continues with
  a new engine.
- Background capture needs the `audio` background mode (`UIBackgroundModes`) and an active session, and Whisper must
  stay off the GPU in the background: see the root README, ["iOS background audio"](../README.md#ios-background-audio).

### macOS (Kotlin/Native)

- Same `AVAudioEngine` capture as iOS, without an audio session (macOS has none; `appleSession` is ignored).
- Add `NSMicrophoneUsageDescription` to the app's `Info.plist` (and the `com.apple.security.device.audio-input`
  entitlement for sandboxed or hardened-runtime apps). macOS asks the user on the first capture; until consent is
  given the microphone delivers silence, which the library cannot detect.

### JVM desktop

- `javax.sound.sampled`: the default `TargetDataLine` as signed 16-bit little-endian PCM, converted to float
  (−32768 → −1.0). The format is the first one the line supports of: the configured rate and channels, then 48 kHz and
  44.1 kHz, each mono then stereo; none → `UNAVAILABLE`.
- A line held by another application fails with `UNAVAILABLE`; a line that stops delivering (unplugged) ends the flow
  with `DEVICE_LOST`.
- macOS: the Java process (or the app bundle that launches it) needs microphone consent (System Settings → Privacy &
  Security → Microphone); without it the line delivers silence, which cannot be detected. Windows and Linux use the
  system's default input device (Windows: Settings → Privacy → Microphone must allow desktop apps).

## Manual verification

Automated tests cover the shared logic (fakes of every platform seam on the JVM, Android host and Apple simulators),
the Android `AudioRecord` handling (`androidHostTest` with a fake recorder, `androidDeviceTest` on an emulator via
`./scripts/ci/run-android-instrumented.sh`, and the showcase's Robolectric test), and the JVM path end to end into
Whisper (`:integration-tests`, `MicrophoneTranscriptionTest`, over a fake `javax.sound` mixer). What needs a person and
real hardware ([`docs/MANUAL_VERIFICATION.md`](../docs/MANUAL_VERIFICATION.md)):

1. **Live dictation on every platform.** Run the showcase's Whisper Studio with a small English model
   (`ggml-tiny.en.bin` or `ggml-base.en.bin`) on an Android phone, an iPhone, and desktops on macOS, Windows and Linux.
   Start live dictation, say "the quick brown fox jumps over the lazy dog", stop. Expected: the words appear as
   committed text; stopping releases the microphone (Android: the microphone indicator disappears; iOS: the orange
   dot disappears; macOS: the menu-bar microphone indicator disappears).
2. **iPhone interruption, route change and background.** On a physical iPhone, start live dictation, then:
   - call the phone from another phone: dictation ends with `INTERRUPTED`: the showcase shows the error
     `AudioCaptureException: The audio session was interrupted (a call, Siri or an alarm); collect again once it
     ends`, the message of that reason only. After hanging up, start dictation again: it works;
   - connect AirPods (or another Bluetooth headset) mid-dictation and keep speaking: dictation continues without an
     error and transcribes the headset microphone. Switch the headset off and on again a few times: dictation never
     hangs;
   - Settings → Developer → Reset Media Services while dictating: dictation continues without an error;
   - with the `audio` background mode enabled (the showcase's iOS app has it), lock the screen while speaking: capture
     continues and the text appears when the app is reopened.
