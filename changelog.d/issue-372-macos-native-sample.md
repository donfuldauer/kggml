### Platforms & distribution

- **A Kotlin/Native macOS sample** (#372): `whisper-only-minimal` now also builds for `macosArm64`, as a command-line executable (`whisper-only-minimal <model> <audio> [--backend CPU_ONLY|GPU|AUTO]`) that prints the backend it ran on, the fallback reason and every segment. It links only `kggml-bom` + `kggml-whisper` from the klibs, and CI transcribes a WAV with it and audits the executable for exactly one ggml and no llama / stable-diffusion symbols.
