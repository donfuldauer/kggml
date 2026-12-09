### Fixes

- **The Linux desktop natives load on Ubuntu 22.04 and newer again** (#329): the `linux-x86_64` and `linux-aarch64` libraries in the `kggml-runtime` and `kggml-runtime-vulkan` jars are built against glibc 2.35 and GCC 12's libstdc++ instead of the build runner's own glibc. In 0.2.0 they needed glibc 2.43, so `KggmlRuntime` failed to load on Ubuntu 24.04, Debian 12 and other current distributions.

### Platforms & distribution

- **Documented Linux baseline for the JVM jars** (#329): glibc 2.35+ with GCC 12's libstdc++ or newer (Ubuntu 22.04, Debian 12, Fedora 36 or later). Every release checks that no shipped Linux library needs more.
