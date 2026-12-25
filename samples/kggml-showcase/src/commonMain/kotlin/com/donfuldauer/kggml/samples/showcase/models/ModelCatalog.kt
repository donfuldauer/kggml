package com.donfuldauer.kggml.samples.showcase.models

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.models.HuggingFaceFile

/** What a catalog model is used for (decides which screen can use it). */
enum class ModelKind(val label: String) {
    WHISPER("Speech (whisper.cpp)"),

    /** A Moonshine streaming model for `kggml-transcribe` (#402): the Whisper Studio runs it with `TranscribeEngine`. */
    MOONSHINE("Speech (transcribe.cpp, Moonshine streaming)"),

    /**
     * A FastConformer model for `kggml-transcribe` with its `kggml-transcribe-fastconformer` add-on (#403, #506): NVIDIA's
     * Nemotron 3.5 ASR streaming and Parakeet TDT v3. The Whisper Studio installs the add-on and runs it with
     * `TranscribeEngine`.
     */
    FASTCONFORMER("Speech (transcribe.cpp, FastConformer)"),
    LLM("LLM (llama.cpp)"),
    VISION_LLM("Vision LLM (llama.cpp + libmtmd)"),
    VISION_PROJECTOR("Vision projector (libmtmd mmproj)"),
    DIFFUSION("Image generation (stable-diffusion.cpp)"),

    /** An ESRGAN / Real-ESRGAN network for `kggml-upscaler` (the Diffusion Studio's "Upscale" action). */
    UPSCALER("Upscaler (ESRGAN)"),

    /** whisper.cpp's Silero voice activity detection model, used by the Whisper Studio's Silero VAD toggle (#302). */
    VAD("Voice activity detection (whisper.cpp Silero VAD)"),

    /** A text-to-speech model for `SpeechSynthesizer` (#414): the chat's "Speak" and voice conversation. */
    TEXT_TO_SPEECH("Text-to-speech (llama.cpp + libmtmd)"),
    TEXT_TO_SPEECH_PROJECTOR("Text-to-speech projector (libmtmd mmproj)"),
}

/**
 * Generation settings a diffusion model is made for, applied when it is chosen for the Diffusion Image Studio (e.g. a
 * distilled turbo model needs few steps and no classifier-free guidance).
 */
data class DiffusionPreset(val steps: Int, val cfgScale: Float, val size: Int) {
    init {
        require(steps >= 1 && cfgScale >= 1f && size > 0) { "invalid preset $this" }
    }

    val label: String get() {
        val cfg = if (cfgScale % 1f == 0f) cfgScale.toInt().toString() else cfgScale.toString()
        return "$steps steps, CFG $cfg, ${size}x$size"
    }
}

/** Where a [CatalogModel] is downloaded from. */
sealed interface CatalogSource {
    /**
     * A file on the Hugging Face Hub, resolved with `HuggingFaceResolver` before the download: pinned to a commit,
     * with the size and LFS SHA-256 the Hub reports (compared with the catalog's [CatalogModel.sha256] before any
     * byte is downloaded).
     */
    @OptIn(ExperimentalKggmlApi::class)
    data class Hub(val file: HuggingFaceFile) : CatalogSource

    /** Any other `https://` URL (a file not on the Hub), downloaded as is. */
    data class Direct(val url: String) : CatalogSource
}

/**
 * One downloadable model of the curated catalog.
 *
 * @property source where the file comes from: the Hugging Face Hub (resolved and pinned) or a direct URL.
 * @property approxSizeBytes approximate size, for display only (never passed as `expectedSizeBytes`; a [CatalogSource.Hub]
 *   download checks the size the Hub reports instead).
 * @property sha256 expected SHA-256 (64 hex digits). Every [CatalogSource.Hub] entry has one (the Hub's LFS digest at
 *   the pinned commit); only a [CatalogSource.Direct] entry may leave it `null`, which downloads unverified and the
 *   UI says so.
 * @property projectorId catalog id of the `mmproj` file a vision LLM or a text-to-speech model needs.
 * @property diffusionPreset settings a diffusion model is made for, applied when it is chosen.
 * @property attribution the credit the model's license requires wherever the app offers it (CC BY 4.0: title, author,
 *   license and source, and that the file was modified), shown on its Models tab entry; `null` when none is required.
 */
data class CatalogModel(
    val id: String,
    val displayName: String,
    val kind: ModelKind,
    val source: CatalogSource,
    val fileName: String,
    val approxSizeBytes: Long,
    val license: String,
    val sha256: String? = null,
    val projectorId: String? = null,
    val diffusionPreset: DiffusionPreset? = null,
    val attribution: String? = null,
) {
    init {
        require(sha256 == null || SHA256.matches(sha256)) { "sha256 must be 64 hex digits" }
    }

    private companion object {
        val SHA256 = Regex("^[0-9a-fA-F]{64}$")
    }
}

/** The credits the catalog's model licenses require, shown on the models' Models tab entries ([CatalogModel.attribution]). */
object ModelAttributions {
    /**
     * The CC BY 4.0 credit of Parakeet TDT 0.6B v3 (`kggml-transcribe-fastconformer/README.md`, "Models"): title,
     * author, license and source, and that the catalog's file is a modified (quantized GGUF) version of it.
     */
    const val PARAKEET_TDT_V3: String =
        "Parakeet TDT 0.6B v3 by NVIDIA, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), " +
            "source https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3. Modified: converted to GGUF and quantized to " +
            "Q4_K_M by the transcribe.cpp project."
}

/** A [CatalogSource.Hub] source: [path] of model repository [repo] at commit [commit]. */
@OptIn(ExperimentalKggmlApi::class)
private fun hub(repo: String, path: String, commit: String): CatalogSource = CatalogSource.Hub(HuggingFaceFile(repo, path, commit))

/**
 * The curated catalog: small public models that run on phones. Every model entry is a Hugging Face Hub file pinned to
 * the commit `main` pointed to on 2026-12-05, with the Hub's LFS SHA-256 of that commit, so every download is
 * resolved, size-checked and SHA-256 verified. The upscaler is not on the Hub: it is a [CatalogSource.Direct] GitHub
 * release asset with its published SHA-256, verified after the download. The "unverified" path remains only for
 * [CatalogSource.Direct] entries without a digest.
 */
val DEFAULT_MODEL_CATALOG: List<CatalogModel> = listOf(
    CatalogModel(
        id = "whisper-tiny-en",
        displayName = "Whisper tiny.en",
        kind = ModelKind.WHISPER,
        source = hub(
            repo = "ggerganov/whisper.cpp",
            path = "ggml-tiny.en.bin",
            commit = "5359861c739e955e79d9a303bcbc70fb988958b1",
        ),
        fileName = "ggml-tiny.en.bin",
        approxSizeBytes = 77_704_715L,
        license = "MIT",
        sha256 = "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f",
    ),
    // Moonshine streaming tiny (Useful Sensors, MIT; English) converted by transcribe.cpp, Q8_0, pinned to the commit
    // `main` pointed to on 2026-12-19: live dictation that commits text while you speak (kggml-transcribe, #402).
    CatalogModel(
        id = "moonshine-streaming-tiny-q8",
        displayName = "Moonshine streaming tiny Q8_0 (English)",
        kind = ModelKind.MOONSHINE,
        source = hub(
            repo = "handy-computer/moonshine-streaming-tiny-gguf",
            path = "moonshine-streaming-tiny-Q8_0.gguf",
            commit = "4125c28c22a76494162094ab3566387cd92fb2f5",
        ),
        fileName = "moonshine-streaming-tiny-Q8_0.gguf",
        approxSizeBytes = 50_462_816L,
        license = "MIT",
        sha256 = "930e4622ad3a24158b91406c30c977fa6a26b34cb32d6ac3e57cfb23383a869e",
    ),
    // NVIDIA Nemotron 3.5 ASR streaming 0.6B (OpenMDW-1.1; 32 language-locales) converted by transcribe.cpp, Q4_K_M,
    // pinned to the commit of benchmarks/models.json: cache-aware streaming with a choice of chunk sizes (1120, 560, 320
    // and 80 ms; TranscribeEngineOptions.streamChunkMs). Needs the kggml-transcribe-fastconformer add-on (#403, #506).
    CatalogModel(
        id = "nemotron-3.5-asr-streaming-q4km",
        displayName = "Nemotron 3.5 ASR streaming 0.6B Q4_K_M (32 languages)",
        kind = ModelKind.FASTCONFORMER,
        source = hub(
            repo = "handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf",
            path = "nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf",
            commit = "53ce288f69326b415aeef030cfcb02a08a8096dd",
        ),
        fileName = "nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf",
        approxSizeBytes = 495_831_520L,
        license = "OpenMDW-1.1",
        sha256 = "41c99fa5fb6f3d35f68e79adc3e755eca2232a8d921178bd647b71194792b8fd",
    ),
    // NVIDIA Parakeet TDT 0.6B v3 (CC-BY-4.0; 25 languages, offline: dictation runs turn by turn) converted by
    // transcribe.cpp, Q4_K_M, pinned to the commit of benchmarks/models.json. CC BY 4.0 requires the attribution below
    // wherever the app offers the model (kggml-transcribe-fastconformer/README.md, "Models").
    CatalogModel(
        id = "parakeet-tdt-0.6b-v3-q4km",
        displayName = "Parakeet TDT 0.6B v3 Q4_K_M (25 languages)",
        kind = ModelKind.FASTCONFORMER,
        source = hub(
            repo = "handy-computer/parakeet-tdt-0.6b-v3-gguf",
            path = "parakeet-tdt-0.6b-v3-Q4_K_M.gguf",
            commit = "d8d8c32cb2017c57e5307767343e97870f8a7f53",
        ),
        fileName = "parakeet-tdt-0.6b-v3-Q4_K_M.gguf",
        approxSizeBytes = 485_425_504L,
        license = "CC-BY-4.0",
        sha256 = "b68557be1e3c40207fd7c4bd9d63f1d3316b963f15325bfb0cc16a8bb0ffd181",
        attribution = ModelAttributions.PARAKEET_TDT_V3,
    ),
    // Silero VAD v6.2.0 (snakers4/silero-vad, MIT) converted for whisper.cpp; pinned to the commit `main` pointed to on
    // 2026-12-13. Loaded next to the Whisper model for the Whisper Studio's Silero VAD toggle (#302).
    CatalogModel(
        id = "silero-vad-v6.2.0",
        displayName = "Silero VAD v6.2.0",
        kind = ModelKind.VAD,
        source = hub(
            repo = "ggml-org/whisper-vad",
            path = "ggml-silero-v6.2.0.bin",
            commit = "9ffd54a1e1ee413ddf265af9913beaf518d1639b",
        ),
        fileName = "ggml-silero-v6.2.0.bin",
        approxSizeBytes = 885_098L,
        license = "MIT",
        sha256 = "2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987",
    ),
    CatalogModel(
        id = "qwen2.5-0.5b-instruct-q4km",
        displayName = "Qwen2.5 0.5B Instruct Q4_K_M",
        kind = ModelKind.LLM,
        source = hub(
            repo = "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            path = "qwen2.5-0.5b-instruct-q4_k_m.gguf",
            commit = "9217f5db79a29953eb74d5343926648285ec7e67",
        ),
        fileName = "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        approxSizeBytes = 491_400_032L,
        license = "Apache-2.0",
        sha256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    ),
    CatalogModel(
        id = "smolvlm-256m-instruct-q8",
        displayName = "SmolVLM 256M Instruct Q8_0",
        kind = ModelKind.VISION_LLM,
        source = hub(
            repo = "ggml-org/SmolVLM-256M-Instruct-GGUF",
            path = "SmolVLM-256M-Instruct-Q8_0.gguf",
            commit = "b9e4379657e1450d04d02eec8e345667265b0a00",
        ),
        fileName = "SmolVLM-256M-Instruct-Q8_0.gguf",
        approxSizeBytes = 175_054_528L,
        license = "Apache-2.0",
        sha256 = "2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65",
        projectorId = "smolvlm-256m-mmproj-q8",
    ),
    CatalogModel(
        id = "smolvlm-256m-mmproj-q8",
        displayName = "SmolVLM 256M projector Q8_0",
        kind = ModelKind.VISION_PROJECTOR,
        source = hub(
            repo = "ggml-org/SmolVLM-256M-Instruct-GGUF",
            path = "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf",
            commit = "b9e4379657e1450d04d02eec8e345667265b0a00",
        ),
        fileName = "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf",
        approxSizeBytes = 103_769_856L,
        license = "Apache-2.0",
        sha256 = "7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd",
    ),
    // Kokoro (#414): 54 voices, 24 kHz, faster than real time on a CPU; the projector holds most of the network.
    CatalogModel(
        id = "kokoro-82m-f32",
        displayName = "Kokoro 82M (text-to-speech)",
        kind = ModelKind.TEXT_TO_SPEECH,
        source = hub(
            repo = "ggml-org/Kokoro-82M-GGUF",
            path = "Kokoro-82M-F32.gguf",
            commit = "ed4a98eab16351c7d803ff011e88267a5b036666",
        ),
        fileName = "Kokoro-82M-F32.gguf",
        approxSizeBytes = 61_774_240L,
        license = "Apache-2.0",
        sha256 = "be19298184f1a2577eb20e4689f1e2b315cbf474c39e113f192991fef3c85c6e",
        projectorId = "kokoro-82m-mmproj-f16",
    ),
    CatalogModel(
        id = "kokoro-82m-mmproj-f16",
        displayName = "Kokoro 82M projector",
        kind = ModelKind.TEXT_TO_SPEECH_PROJECTOR,
        source = hub(
            repo = "ggml-org/Kokoro-82M-GGUF",
            path = "mmproj-Kokoro-82M-F16.gguf",
            commit = "ed4a98eab16351c7d803ff011e88267a5b036666",
        ),
        fileName = "mmproj-Kokoro-82M-F16.gguf",
        approxSizeBytes = 208_456_512L,
        license = "Apache-2.0",
        sha256 = "071d20f53b7c5d64b08a24bff5dfb77c2ea0df843a7c6c2356998a735ec6929d",
    ),
    // Distilled SD 2.1 (SD-Turbo): a usable 512x512 image in 1-4 steps without classifier-free guidance, i.e. 1-4
    // UNet passes instead of 40 for SD 1.5 at 20 steps with CFG. f16 weights with q8_0 matrices for stable-diffusion.cpp
    // (its upstream SHA-256 is verified on download).
    CatalogModel(
        id = "sd-turbo-q8",
        displayName = "SD-Turbo Q8_0 (fast: 4 steps, CFG 1)",
        kind = ModelKind.DIFFUSION,
        source = hub(
            repo = "Green-Sky/SD-Turbo-GGUF",
            path = "sd_turbo-f16-q8_0.gguf",
            commit = "19a31586d02d64a73b4419bc193b3ecfaf38e1f0",
        ),
        fileName = "sd_turbo-f16-q8_0.gguf",
        approxSizeBytes = 2_023_745_376L,
        license = "Stability AI Community License (Powered by Stability AI)",
        sha256 = "d50be7655f0a554cf8041c145d88b210bd5f3c545423119dee62ae08cae51580",
        diffusionPreset = DiffusionPreset(steps = 4, cfgScale = 1f, size = 512),
    ),
    CatalogModel(
        id = "sd-v1-5-pruned-emaonly",
        displayName = "Stable Diffusion v1.5 (pruned, EMA only; slow on phones)",
        kind = ModelKind.DIFFUSION,
        source = hub(
            repo = "stable-diffusion-v1-5/stable-diffusion-v1-5",
            path = "v1-5-pruned-emaonly.safetensors",
            commit = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        ),
        fileName = "v1-5-pruned-emaonly.safetensors",
        approxSizeBytes = 4_265_146_304L,
        license = "CreativeML OpenRAIL-M",
        sha256 = "6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa",
    ), // Real-ESRGAN x4plus anime (6 RRDB blocks, 17.9 MB): the Diffusion Studio's "Upscale x4" with kggml-upscaler. A
    // GitHub release asset of xinntao/Real-ESRGAN (not on the Hub), checked against its published SHA-256.
    CatalogModel(
        id = "realesrgan-x4plus-anime-6b",
        displayName = "Real-ESRGAN x4plus anime 6B (upscales x4)",
        kind = ModelKind.UPSCALER,
        source = CatalogSource.Direct(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        ),
        fileName = "RealESRGAN_x4plus_anime_6B.pth",
        approxSizeBytes = 17_938_799L,
        license = "BSD-3-Clause",
        sha256 = "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
    ),
)
