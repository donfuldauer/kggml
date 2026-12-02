# Module kggml-runtime-vulkan

Optional GPU add-on: ggml's Vulkan backend as a dynamically loaded backend module linked against the shared `libggml-base` of `kggml-runtime`, for Android (API 28+) and desktop Linux x86_64. Adding the dependency is all it takes: `kggml-runtime` registers it at run time. It is a no-op on Windows, macOS and iOS.
