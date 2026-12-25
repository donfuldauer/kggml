### Fixes

- **Closing an engine no longer blocks or deadlocks on iOS and macOS** (#534): `close()` on any engine waited there until the native call running on the engine's thread had ended, which could freeze the UI when called on the main thread, and never returned when called on the engine's own thread, for example from a `Dispatchers.Unconfined` coroutine right after an engine call. It now returns at once from any thread, as on Android and the JVM. Native memory is still freed on the engine's thread, and `closeAndAwait()` still waits for that.
