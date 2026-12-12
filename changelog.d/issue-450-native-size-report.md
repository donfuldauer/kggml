### Platforms & distribution

- **Smaller Android apps without the CPU variants you do not need** (#450): the runtime loads the best ggml CPU variant
  that is present, so an app may leave some of the seven `arm64-v8a` variants (about 0.9 MB each) out of its APK with
  `packaging { jniLibs { excludes += ... } }`, keeping `libggml-cpu-android_armv8.0_1.so`. How, and what it costs in
  speed: the runtime's README, "Dropping CPU variants from an app". `docs/MODULES.md` lists which
  modules an app needs and what each one costs in native size.

### Internal

- **Native size budgets** (#450): CI strips and measures every shipped native library after the Android build and
  fails when one grows more than 5 % past its budget (`scripts/ci/native-size-report.sh`,
  `scripts/ci/native-size-budget.txt`), so the opt-in modularity stays measurable.
