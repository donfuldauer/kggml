# Module kggml-runtime

The single shared dynamic `ggml` runtime that every engine links against, so an app carries exactly one copy of `ggml`: `ggml-base`, the CPU backend (on Android one module per CPU variant, the best one loaded at run time), Metal with an embedded `.metallib` on Apple platforms and Vulkan on desktop when enabled. It ships `GgmlRuntime.xcframework` (iOS and macOS), `libggml.so` (Android) and the JVM desktop native libraries, and registers the optional GPU add-ons found in the app.
