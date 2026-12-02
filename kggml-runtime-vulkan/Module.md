# Module kggml-runtime-vulkan

Optional GPU add-on: ggml's Vulkan backend as a dynamically loaded backend module linked against the shared `libggml-base` of `kggml-runtime`, for Android (API 28+) and desktop Linux and Windows x86_64. Adding the dependency is all it takes: `kggml-runtime` registers it at run time. It is a no-op on macOS and iOS (Metal) and on arm64 desktops.
