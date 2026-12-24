# Spike: text-to-speech through libmtmd

Issue #414. Question: which of the speech models the pinned llama.cpp (`7b74cb92`) generates audio with can Kggml ship
first, what do they cost on a device, and what API and native layout expose them?

The measurements come from a throwaway C++ driver (not committed) that calls `mtmd_helper_gen_audio_*`
(`tools/mtmd/mtmd-helper.h`) and links Kggml's own host libraries: `libkggml_llama`, `libkggml_llama_mtmd` and the
runtime's ggml.

## Verdict

**Go: a `SpeechSynthesizer` class in `:kggml-llama-multimodal`, with Kokoro-82M and Pocket TTS as the first two
models.** `libkggml_llama_mtmd` already contains every graph they need.

- **Kokoro-82M** (Apache-2.0): 54 built-in voices and a speed control. RTF 0.8 on 4 threads. It produces a whole
  segment at once, so the first audio takes as long as the first sentence.
- **Pocket TTS** (CC-BY-4.0, attribution required): the fastest model measured (RTF 0.35 on 4 threads), and it streams:
  first audio after 0.6 s. It is the voice-cloning model of the pair, with the weights that support cloning.
- **Qwen3-TTS is not a first model.** 0.6B Q8_0 runs at RTF 2.6 with a 3 GB peak and 13 s to the first audio.
- **Cancellation works in the middle of a decode** without a llama.cpp patch (section 4).
- **Long text must be split into sentences by Kggml,** for latency and because Kokoro's text template exceeds the
  template execution budget of #335 on long input (section 3).

Not measured: any phone, and Metal. The session had neither a device nor a macOS host. See "Open points".

## 1. Models

Licenses are those of the model repositories on Hugging Face at the time of the spike.

| Model | License | Documented by Kggml | Notes |
| --- | --- | --- | --- |
| Kokoro-82M | Apache-2.0 | **yes, first** | not autoregressive; predefined voices; no cloning; `speed` |
| Pocket TTS | CC-BY-4.0 | **yes, first** | autoregressive, continuous latents; predefined voices; cloning only with the gated `kyutai/pocket-tts` weights |
| Qwen3-TTS 0.6B / 1.7B Base | Apache-2.0 | later | cloning; needs a sampled backbone token per frame; too slow and large for phones |
| Soprano-1.1-80M, tiny-voca, ZONOS3-Mini, VoxCPM2 | Apache-2.0 | later | not run |
| Chatterbox, Chatterbox Turbo | MIT | later | not run |
| LFM3-Audio | LFM 1.0 (custom) | no | not a standard permissive license |
| Fish Audio S2 Pro | Fish Audio Research License | no | custom license, not permissive |
| Drama 3 | Fish Audio Community License | no | custom license, not permissive |

The three models run in the spike need only libllama, libmtmd and `mtmd-helper` on the CPU, with one exception: Kokoro's
**English** text needs the GGUF's Jinja `tts` template and `common/chat-tts-norm.cpp` (section 3).

## 2. Measurements

Host: Linux x86_64, Intel Xeon @ 2.10 GHz, 4 vCPU, CPU backend, otherwise idle. One sentence ("The quick brown fox jumps
over the lazy dog, and then it runs back into the quiet forest."), ~5 s of 24 kHz mono audio. RTF is processing time
divided by audio duration (below 1 is faster than real time). Ranges are repeated runs.

| Model (files) | Threads | Load | First audio | RTF | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| Kokoro-82M (F32 62 MB + F16 projector 208 MB) | 4 | 389 ms + 121 ms dictionaries | 4.3–4.9 s | 0.76–0.86 | 565 MB |
| Kokoro-82M, short sentence (1.65 s of audio) | 4 | 361 ms | 1.4–1.5 s | 0.85–0.92 | 465 MB |
| Kokoro-82M | 2 | 468 ms | 8.7 s | 1.53 | 566 MB |
| Pocket TTS English (159 MB + projector 43 MB) | 4 | 42 ms | **0.58–0.62 s** | **0.35–0.36** | 326 MB |
| Pocket TTS English | 2 | 95 ms | 1.14 s | 0.77 | 318 MB |
| Qwen3-TTS 0.6B (Q8_0 646 MB + projector 587 MB), cloning | 4 | 547 ms | 13.1 s | 2.60 | 3,054 MB |

- **These are not phone numbers.** The 2-thread rows are only a hint at a slower CPU. On them Pocket TTS keeps up with
  playback and Kokoro does not. The implementation's `:benchmarks` scenario makes the measurement repeatable, and the
  device run is a manual check.
- Speech recognition (Whisper base.en) of all three outputs returned the input sentence word for word, so the audio is
  intelligible. How natural it sounds needs a listener.
- Kokoro's audio for one `set_input` arrives in a single piece at flush. Pocket TTS decodes every 8 frames (0.64 s).
  Qwen3-TTS decodes every 72 frames (~6 s), which explains most of its delay.

## 3. Text handling

- **Kokoro reads phonemes.** `tools/tts` renders the GGUF's `tts` chat template (29,450 characters of Jinja), which
  normalises English ("3:30 pm", "$25") and looks words up in dictionaries stored in the GGUF, including a
  letter-to-sound table for unknown words. `mtmd_gen_audio_g2p` is not involved: at this pin it only serves tiny-voca.
  Other languages have no such front end: they need phoneme input. A segment holds at most 510 phonemes.
- **Pocket TTS takes plain text** and has no `tts` template. Upstream splits it at 50 tokens by itself.
- **The template is quadratic in the text length** (`ns.out = [ps] + ns.out` per word). Under the engine's #335 budget:

  | Text in one call | Result |
  | --- | --- |
  | 93 characters | 22 ms |
  | 465 characters | 81 ms |
  | 3,720 characters | refused: more than 1,014,896 array entries |

  The budget is right to refuse it, and stays as it is. Kggml splits text into sentences, and an over-long sentence at
  clauses or words, before rendering. That also gives Kokoro streaming at sentence granularity.

**Where the template engine comes from.** `libkggml_llama` already contains the metered Jinja engine; the multimodal
library does not. Measured on x86_64, stripped:

| Option | Added size |
| --- | --- |
| Private Jinja, JSON and `chat-tts-norm` copy in `libkggml_llama_mtmd` | 720 KB |
| `chat-tts-norm.cpp` compiled into `libkggml_llama`, next to its Jinja | **52 KB** |

The second is chosen: the engine gains an internal add-on interface that renders a `tts` prompt. This departs from the issue, which puts the normaliser in
`:kggml-llama-multimodal`. The public API still lives there; only 52 KB of code, far below the ~250 KB module threshold
of `docs/MODULES.md`, moves to where its dependency already is, and the template keeps running under the #335 budget.

## 4. Safety rules

- **Abort (rule 3).** The backbone uses llama.cpp's abort callback. libmtmd has none, but `mtmd_context_params.cb_eval`
  reaches `ggml_backend_sched_set_eval_callback`, and a callback that returns `false` ends the graph early. Kokoro,
  whose decode of a 5 s sentence takes over 4 s, with a check every 8 nodes:

  | Abort requested at | Returned after | In |
  | --- | --- | --- |
  | 0.1 s, 0.3 s | 447 ms, 281 ms | the backbone and the host-side duration step (the driver checks neither; the engine's abort callback covers the backbone) |
  | 1 s, 2 s, 3 s | 29 ms, 14 ms, 13 ms | the graphs |

  The callback cost nothing measurable (RTF 0.82–0.83 with it, 0.83–0.97 without). **The scheduler reports success after
  such an abort**, so the caller must check its own flag and discard the output, which is not computed audio. In Kokoro's
  code the skipped values reach only floating-point maths, never a size or an index. On a GPU the callback also
  splits command buffers, so the interval needs checking there.
- **Threading.** One llama context, one projector and one helper per synthesizer, all on its serial dispatcher.
- **Exceptions.** The new entry points are `extern "C"` functions with `try`/`catch`, like the rest of
  `kggml_llama_mtmd.h`. The Jinja engine throws, so its call is guarded inside `libkggml_llama`.
- **Zero copy.** Voices and speaker clips are passed in memory (`mtmd_bitmap_init_from_audio`); no temporary files.

## 5. API

A separate class, not `LlamaEngine.speak()`: the speech model is a different GGUF from the chat model, its context needs
`embeddings = true` and its own size, and a voice assistant keeps both loaded with independent lifetimes. Names may still
change in the implementation PR; everything is `@ExperimentalKggmlApi`.

```kotlin
// :kggml-llama-multimodal
public class SpeechSynthesizer : InferenceEngine {
    public val sampleRate: Int
    public val supportedVoices: List<String>
    public val supportsSpeakerReference: Boolean

    /** Mono PCM in [-1, 1], in playback order. Cancelling the collector stops generation. */
    public fun speak(text: String, options: SpeechOptions = SpeechOptions()): Flow<FloatArray>
}

public class SpeechOptions(
    public val voice: String? = null,
    public val speakerReference: SpeakerReference? = null, // PCM and its sample rate
    public val language: String? = null,
    public val seed: Int? = null,
)
```

- The native side is its own set of functions in `libkggml_llama_mtmd` that owns model, context and projector, so the
  Kotlin class does not depend on `LlamaEngine`'s internals.
- A model that is not one of the supported families, an unknown voice, or a speaker reference on a model that cannot
  clone fails with a typed `InferenceException`.
- **A speech-only app depends on `kggml-llama` and `kggml-llama-multimodal`.** The synthesis code shares libmtmd with
  image and audio input, so a third module would save nothing natively.

## 6. Tests and fixtures

Real weights are too large for the repository. As for the audio-input tests, CTest and `jvmTest` use tiny randomly
initialised GGUFs of both architectures generated by first-party code (MIT, recorded in `NOTICE`). They check shape,
sample count, streaming and cancellation; their audio is noise. `:benchmarks` covers a real model.

## Open points

- **Phone-class CPU:** RTF and memory on a real arm64 device, and listening to the output. There is nothing to run on a
  device before the API exists, so the implementation PR adds the procedure and its `docs/MANUAL_VERIFICATION.md` line.
- **Metal, Vulkan, OpenCL:** not run. The macOS CI job will exercise the tiny models on Apple; until a GPU run with real
  weights is compared with the CPU, the synthesizer should default to the CPU.
- **Pocket TTS cloning** was not run: its weights are gated. The ungated weights reject a speaker clip.
- **Quantised Kokoro and Pocket TTS** files were not measured.
