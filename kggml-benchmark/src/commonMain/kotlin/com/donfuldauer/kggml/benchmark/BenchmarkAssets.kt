package com.donfuldauer.kggml.benchmark

/** Which engine a [BenchmarkModel] is measured with. */
enum class BenchmarkEngine { WHISPER, LLAMA }

/**
 * A downloadable benchmark input, pinned to an immutable URL (a Hugging Face / GitHub revision) and verified by SHA-256
 * on download, so every device measures byte-identical models. Nothing here is committed to the repository.
 *
 * @property id stable identifier used in reports and in the `kggml.benchmark.models` filter.
 * @property url immutable download URL.
 * @property sha256 lowercase hex SHA-256 of the file.
 * @property sizeBytes exact file size.
 * @property license SPDX licence of the file (benchmarks only use permissively licensed models).
 */
data class BenchmarkAsset(
    val id: String,
    val url: String,
    val sha256: String,
    val sizeBytes: Long,
    val license: String,
) {
    /** File name in the benchmark cache directory. */
    val fileName: String get() = url.substringAfterLast('/')
}

/**
 * A model benchmarked by the harness.
 *
 * @property asset the model file.
 * @property engine the engine that loads it.
 * @property family model family + size, e.g. `smollm2-135m` (profiles are keyed by model class, not exact file).
 * @property quantization ggml quantization of the weights, e.g. `Q4_0`, `Q4_K_M`, `Q5_1`.
 */
data class BenchmarkModel(
    val asset: BenchmarkAsset,
    val engine: BenchmarkEngine,
    val family: String,
    val quantization: String,
) {
    /** Shortcut for [BenchmarkAsset.id]. */
    val id: String get() = asset.id
}

/** The pinned benchmark inputs. */
object BenchmarkAssets {
    private const val WHISPER_REPO = "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1"
    private const val SMOLLM2_REPO =
        "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c"
    private const val QWEN25_REPO =
        "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67"

    /**
     * 11 s of 16 kHz mono 16-bit speech ("And so my fellow Americans…"), public domain, from the whisper.cpp commit the
     * SDK pins (`NOTICE`).
     */
    val JFK_WAV: BenchmarkAsset = BenchmarkAsset(
        id = "jfk-wav",
        url = "https://raw.githubusercontent.com/ggml-org/whisper.cpp/197887742188b0ca0368e350b6815e57a80e1375/samples/jfk.wav",
        sha256 = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e",
        sizeBytes = 352_078,
        license = "public-domain",
    )

    val WHISPER_TINY_EN_Q5_1: BenchmarkModel = whisper(
        id = "whisper-tiny.en-q5_1",
        file = "ggml-tiny.en-q5_1.bin",
        sha256 = "c77c5766f1cef09b6b7d47f21b546cbddd4157886b3b5d6d4f709e91e66c7c2b",
        size = 32_166_155,
        family = "whisper-tiny",
    )

    val WHISPER_BASE_EN_Q5_1: BenchmarkModel = whisper(
        id = "whisper-base.en-q5_1",
        file = "ggml-base.en-q5_1.bin",
        sha256 = "4baf70dd0d7c4247ba2b81fafd9c01005ac77c2f9ef064e00dcf195d0e2fdd2f",
        size = 59_721_011,
        family = "whisper-base",
    )

    val SMOLLM2_135M_Q4_0: BenchmarkModel = llama(
        asset = apache2(
            id = "smollm2-135m-q4_0",
            url = "$SMOLLM2_REPO/SmolLM2-135M-Instruct-Q4_0.gguf",
            sha256 = "bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03",
            size = 91_893_088,
        ),
        family = "smollm2-135m",
        quantization = "Q4_0",
    )

    val SMOLLM2_135M_Q4_K_M: BenchmarkModel = llama(
        asset = apache2(
            id = "smollm2-135m-q4_k_m",
            url = "$SMOLLM2_REPO/SmolLM2-135M-Instruct-Q4_K_M.gguf",
            sha256 = "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
            size = 105_454_432,
        ),
        family = "smollm2-135m",
        quantization = "Q4_K_M",
    )

    val SMOLLM2_135M_Q8_0: BenchmarkModel = llama(
        asset = apache2(
            id = "smollm2-135m-q8_0",
            url = "$SMOLLM2_REPO/SmolLM2-135M-Instruct-Q8_0.gguf",
            sha256 = "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83",
            size = 144_811_360,
        ),
        family = "smollm2-135m",
        quantization = "Q8_0",
    )

    val QWEN25_05B_Q4_0: BenchmarkModel = llama(
        asset = apache2(
            id = "qwen2.5-0.5b-q4_0",
            url = "$QWEN25_REPO/qwen2.5-0.5b-instruct-q4_0.gguf",
            sha256 = "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed",
            size = 428_730_208,
        ),
        family = "qwen2.5-0.5b",
        quantization = "Q4_0",
    )

    val QWEN25_05B_Q4_K_M: BenchmarkModel = llama(
        asset = apache2(
            id = "qwen2.5-0.5b-q4_k_m",
            url = "$QWEN25_REPO/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            sha256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
            size = 491_400_032,
        ),
        family = "qwen2.5-0.5b",
        quantization = "Q4_K_M",
    )

    /** Every benchmark model, smallest first. */
    val ALL_MODELS: List<BenchmarkModel> = listOf(
        WHISPER_TINY_EN_Q5_1,
        WHISPER_BASE_EN_Q5_1,
        SMOLLM2_135M_Q4_0,
        SMOLLM2_135M_Q4_K_M,
        SMOLLM2_135M_Q8_0,
        QWEN25_05B_Q4_0,
        QWEN25_05B_Q4_K_M,
    )

    private fun whisper(id: String, file: String, sha256: String, size: Long, family: String) = BenchmarkModel(
        asset = BenchmarkAsset(id, "$WHISPER_REPO/$file", sha256, size, "MIT"),
        engine = BenchmarkEngine.WHISPER,
        family = family,
        quantization = "Q5_1",
    )

    /** A llama model: [asset] from [apache2], [family] and [quantization] for profile matching. */
    private fun llama(asset: BenchmarkAsset, family: String, quantization: String) =
        BenchmarkModel(asset = asset, engine = BenchmarkEngine.LLAMA, family = family, quantization = quantization)

    /** An Apache-2.0 licensed file. */
    private fun apache2(id: String, url: String, sha256: String, size: Long) = BenchmarkAsset(id, url, sha256, size, "Apache-2.0")
}
