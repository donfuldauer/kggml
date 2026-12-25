package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenLogprobs
import com.donfuldauer.kggml.llama.grammar.JsonSchemaToGbnf

/**
 * KV-cache and batching configuration of a [LlamaEngine], fixed at construction time.
 *
 * @property contextLength context window in tokens (prompt + generated text kept in the KV cache).
 *   [MODEL_CONTEXT_LENGTH] (`0`) uses the model's training length, which can be very large (and memory hungry)
 *   for modern models. A model with absolute position embeddings (GPT-2, StarCoder) never uses more than its training
 *   length for one sequence ([LlamaEngine.contextLength]).
 * @property batchSize maximum tokens per `llama_decode()` call during prompt processing; longer prompts are split.
 * @property microBatchSize physical micro-batch size, `0` (default) = [batchSize]. Some vision models (Gemma 3, most
 *   Gemma 4 sizes) decode an image with non-causal attention, which needs its tokens in one micro-batch: with a value
 *   below the smaller of [batchSize] and the tokens of the image (256 for Gemma 3), a prompt with an image fails with
 *   [com.donfuldauer.kggml.core.InvalidInputException]. Leave it at `0` for them.
 * @property embeddingPooling how [LlamaEngine.embed] pools token embeddings into one vector.
 * @property embeddingContextLength context window of the embedding context created lazily by
 *   [LlamaEngine.embed]. Inputs must fit in one batch of this size, which the texts of one batch of
 *   `embed(texts)` share: a larger value batches more of them, for more memory. It does not raise the limit of a model
 *   with absolute position embeddings (BERT, often 512 tokens): a text beyond its
 *   [LlamaModelInfo.trainContextLength] is rejected. The context of [LlamaEngine.rerank]
 *   has the same size: a query and one document must fit in it together.
 * @property maxOutputs most output rows (logits) one `llama_decode()` call of the generation context may compute
 *   (llama.cpp's `n_outputs_max`), or `null` (default) for [batchSize]. llama.cpp reserves `n_vocab x maxOutputs x 4`
 *   bytes of logits in the compute buffer, which for a large-vocabulary model at the default [batchSize] can be
 *   hundreds of MiB (Qwen3.5, 248k-token vocabulary: about 485 MiB at 512; measured on Qwen3.5 0.8B on the CPU,
 *   `1` takes the compute buffer from 501 MiB to 39 MiB). Generation, chat and image prompts only
 *   ever read the last token's logits, so `1` removes almost all of it without slowing them down (prompts are still
 *   evaluated [batchSize] tokens at a time). [LlamaEngine.score] needs one row per scored token: it then splits its
 *   evaluation into more `llama_decode()` calls of at most [maxOutputs] scored tokens each, which is slower for
 *   long spans and gives what scoring with `batchSize = maxOutputs` would (quantized models' logits vary slightly
 *   with the batch width). Encoder-decoder models ignore it, and the [LlamaEngine.embed]
 *   context (every token is an output) does not use it. Size an estimate with the same value
 *   (`LlmRamEstimateOptions.maxOutputs` in `kggml-model-manager`). Must be >= 1. Experimental: the knob may be
 *   replaced by automatic sizing (#395). Reading it requires `@OptIn(ExperimentalKggmlApi::class)`; passing it to
 *   the constructor or to `copy` uses experimental API too.
 * @property embeddingMaxSequences most texts `LlamaEngine.embed(texts)` evaluates in one batch
 *   (`1..`[MAX_EMBEDDING_SEQUENCES]); together they also hold at most [embeddingContextLength] tokens. `1` evaluates
 *   them one by one. A recurrent or hybrid model (Mamba, RWKV, LFM2) allocates its state once per sequence, so lower it
 *   there. `embed(text)` alone never allocates more than one sequence. [LlamaEngine.rerank] scores up to as many
 *   documents per batch. Experimental (#417), like [maxOutputs].
 * @property maxSequences most sequences [LlamaEngine.generateBatch] and [LlamaEngine.generateContinuations] generate at
 *   once (`1..`[MAX_SEQUENCES], default `1`); at most [batchSize], and at most [maxOutputs] when that is set. They share
 *   [contextLength], so raise it to give each its room: the KV cache does not grow with [maxSequences]. A recurrent or
 *   hybrid model (Mamba, RWKV, LFM2) allocates its state once per sequence. Everything else works on one sequence as
 *   with `1`, except that a draft model ([LlamaEngineOptions.draftModel]) needs `1`. Experimental: new in
 *   0.7 with the batch API it configures (#421); needs the opt-in like [maxOutputs].
 */
public data class LlamaContextConfig(
    val contextLength: Int = DEFAULT_CONTEXT_LENGTH,
    val batchSize: Int = DEFAULT_BATCH_SIZE,
    val microBatchSize: Int = 0,
    val embeddingPooling: LlamaPooling = LlamaPooling.MODEL_DEFAULT,
    val embeddingContextLength: Int = DEFAULT_EMBEDDING_CONTEXT_LENGTH,
    @IntroducedAt("0.4.0") @property:ExperimentalKggmlApi val maxOutputs: Int? = null,
    @IntroducedAt("0.7.0") @property:ExperimentalKggmlApi val embeddingMaxSequences: Int = DEFAULT_EMBEDDING_MAX_SEQUENCES,
    @IntroducedAt("0.7.0") @property:ExperimentalKggmlApi val maxSequences: Int = 1,
) {
    init {
        require(contextLength >= 0) { "contextLength must be >= 0 (0 = model training length), was $contextLength" }
        require(batchSize >= 1) { "batchSize must be >= 1, was $batchSize" }
        require(microBatchSize >= 0) { "microBatchSize must be >= 0 (0 = batchSize), was $microBatchSize" }
        require(embeddingContextLength >= 1) { "embeddingContextLength must be >= 1, was $embeddingContextLength" }
        require(maxOutputs == null || maxOutputs >= 1) { "maxOutputs must be >= 1 (null = batchSize), was $maxOutputs" }
        require(embeddingMaxSequences in 1..MAX_EMBEDDING_SEQUENCES) {
            "embeddingMaxSequences must be in 1..$MAX_EMBEDDING_SEQUENCES, was $embeddingMaxSequences"
        }
        require(maxSequences in 1..MAX_SEQUENCES) { "maxSequences must be in 1..$MAX_SEQUENCES, was $maxSequences" }
        require(maxSequences <= batchSize) { "maxSequences ($maxSequences) must be <= batchSize ($batchSize)" }
        require(maxOutputs == null || maxSequences <= maxOutputs) { "maxSequences ($maxSequences) must be <= maxOutputs ($maxOutputs)" }
    }

    /** Constants and factory functions of [LlamaContextConfig]. */
    public companion object {
        /** [contextLength] sentinel: use the model's training context length. */
        public const val MODEL_CONTEXT_LENGTH: Int = 0

        /** Default [contextLength] in tokens. */
        public const val DEFAULT_CONTEXT_LENGTH: Int = 4096

        /** Default [batchSize] in tokens. */
        public const val DEFAULT_BATCH_SIZE: Int = 512

        /** Default [embeddingContextLength] in tokens. */
        public const val DEFAULT_EMBEDDING_CONTEXT_LENGTH: Int = 512

        /** Default [embeddingMaxSequences]. */
        @ExperimentalKggmlApi
        public const val DEFAULT_EMBEDDING_MAX_SEQUENCES: Int = 64

        /** Largest [embeddingMaxSequences]: llama.cpp's limit of sequences per context (`LLAMA_MAX_SEQ`). */
        @ExperimentalKggmlApi
        public const val MAX_EMBEDDING_SEQUENCES: Int = 256

        /**
         * Largest [maxSequences]: llama.cpp's limit of sequences per context (`LLAMA_MAX_SEQ`).
         *
         * Experimental: new in 0.7 with [maxSequences] (#421).
         */
        @ExperimentalKggmlApi
        public const val MAX_SEQUENCES: Int = 256

        /** All defaults: 4096-token context, 512-token batches, the model's own embedding pooling. */
        public val DEFAULT: LlamaContextConfig = LlamaContextConfig()
    }
}

/** Pooling of token embeddings into a sequence embedding (`llama_pooling_type`). */
public enum class LlamaPooling(internal val nativeValue: Int) {
    /** The model's own default (e.g. MEAN or CLS for embedding models, NONE for causal LMs). */
    MODEL_DEFAULT(-1),

    /** No pooling: the embedding of the last input token. */
    NONE(0),
    MEAN(1),
    CLS(2),
    LAST(3),
}

/**
 * LLM-specific construction options of a [LlamaEngine].
 *
 * @property gpuDevice index among the GPU devices of the selected kind (Metal / Vulkan).
 * @property allowBackendFallback when the requested backend is unavailable, fall back along
 *   [ComputeBackend.fallback] (eventually [ComputeBackend.CPU_ONLY]) instead of failing. A GPU backend counts as
 *   unavailable when its context fails the load-time warm-up (a few short decodes on the GPU), e.g. a compute
 *   pipeline the GPU driver cannot build.
 * @property useMlock lock the model weights in RAM (`mlock`).
 * @property projectorPath multimodal projector GGUF (`mmproj-*.gguf`) matching the model. When set, it is loaded
 *   with libmtmd next to the model, on the same backend ([com.donfuldauer.kggml.core.ComputeBackend.CPU_ONLY]
 *   creates no GPU backend for the image encoder either), and enables the image overloads of
 *   [LlamaEngine.generate]. `null` = text only; must not be empty or contain NUL characters. Needs the multimodal
 *   add-on `com.donfuldauer:kggml-llama-multimodal` (call `LlamaMultimodal.install()` first); without it creating the
 *   engine fails with [com.donfuldauer.kggml.core.InvalidInputException].
 * @property imageMinTokens minimum embeddings per image for projectors with dynamic resolution, `0` = the
 *   projector's default.
 * @property imageMaxTokens maximum embeddings per image for projectors with dynamic resolution, `0` = the
 *   projector's default.
 * @property loraAdapters LoRA adapters loaded with the model, in this order, each applied with its
 *   [LlamaLoraAdapter.scale]; change the scales at run time with [LlamaEngine.setLoraScales]. An adapter that does
 *   not fit the model fails the engine's creation ([LlamaLoraAdapter] lists how). Experimental (#296).
 * @property draftModel a small model sharing the model's tokenizer for speculative decoding of text prompts (#299):
 *   it proposes tokens the model verifies in one batched decode, so the output stays the model's own, only faster
 *   when the drafts are accepted; `null` (default) = plain decoding. See [LlamaDraftModel]. Experimental (#299).
 *
 * Experimental: [projectorPath], [imageMinTokens] and [imageMaxTokens] are vision input, which follows libmtmd, whose
 * API and marker conventions are still changing upstream. Reading them requires `@OptIn(ExperimentalKggmlApi::class)`;
 * passing them to the constructor or to `copy` cannot be checked by the compiler, but uses experimental API too.
 */
public data class LlamaEngineOptions(
    val gpuDevice: Int = 0,
    val allowBackendFallback: Boolean = true,
    val useMlock: Boolean = false,
    @property:ExperimentalKggmlApi
    val projectorPath: String? = null,
    @property:ExperimentalKggmlApi
    val imageMinTokens: Int = 0,
    @property:ExperimentalKggmlApi
    val imageMaxTokens: Int = 0,
    @IntroducedAt("0.5.0") @property:ExperimentalKggmlApi val loraAdapters: List<LlamaLoraAdapter> = emptyList(),
    @IntroducedAt("0.5.0") @property:ExperimentalKggmlApi val draftModel: LlamaDraftModel? = null,
) {
    init {
        require(gpuDevice >= 0) { "gpuDevice must be >= 0, was $gpuDevice" }
        require(projectorPath == null || projectorPath.isNotEmpty()) { "projectorPath must not be empty (use null)" }
        require(projectorPath == null || '\u0000' !in projectorPath) { "projectorPath must not contain NUL characters" }
        require(imageMinTokens >= 0) { "imageMinTokens must be >= 0, was $imageMinTokens" }
        require(imageMaxTokens >= 0) { "imageMaxTokens must be >= 0, was $imageMaxTokens" }
        require(imageMaxTokens == 0 || imageMaxTokens >= imageMinTokens) {
            "imageMaxTokens ($imageMaxTokens) must be >= imageMinTokens ($imageMinTokens)"
        }
    }
}

/**
 * A LoRA adapter GGUF applied on top of the base model of a [LlamaEngine] ([LlamaEngineOptions.loraAdapters], #296):
 * a fine-tune (a persona, an output format, a domain) stored as a few MB of low-rank weights next to one copy of the
 * base model. Convert it with llama.cpp's `convert_lora_to_gguf.py --base <the base model>` for the same base model.
 *
 * The adapter's tensors are read into memory when the engine is created (they are not memory-mapped; on offloaded
 * GPU layers they live in GPU memory) and stay there until it closes. Creating the engine fails with
 * [com.donfuldauer.kggml.core.ModelLoadException] when the file cannot be opened or is not a GGUF file, and with
 * [com.donfuldauer.kggml.core.InvalidInputException] when it is not a LoRA adapter (e.g. a base model), was converted
 * for another architecture, is an activated LoRA (aLoRA, not supported), or llama.cpp rejects its tensors (another
 * base model of the same architecture, a truncated file, or a buffer that could not be allocated).
 *
 * Experimental: marked on its constructor and properties, not the class, because the stable [LlamaEngineOptions]
 * constructor names it (#293).
 *
 * @property path the adapter GGUF file; must not be empty or contain NUL characters.
 * @property scale how strongly the adapter applies: `1` as trained, `0` loaded but inactive, negative values subtract
 *   it. Must be finite.
 */
public data class LlamaLoraAdapter @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi val path: String,
    @property:ExperimentalKggmlApi val scale: Float = 1f,
) {
    init {
        require(path.isNotEmpty()) { "path must not be empty" }
        require('\u0000' !in path) { "path must not contain NUL characters" }
        require(scale.isFinite()) { "scale must be finite, was $scale" }
    }
}

/**
 * An image attached to a multimodal prompt ([LlamaEngine.generate] with images or media). Images live in memory only: the
 * bytes are handed to libmtmd zero-copy (pinned for the duration of tokenization, never copied by Kotlin, never
 * written to a temporary file) and must not be modified until the `generate` collection has started evaluating.
 *
 * Equality is by content (bytes, or dimensions and pixels), read from the caller-owned arrays each time it is checked,
 * so do not modify an image's bytes after passing it to the engine: an image changed later no longer equals the one a
 * chat history recorded. [toString] prints sizes only.
 *
 * Experimental: vision input follows libmtmd, whose API and marker conventions are still changing upstream.
 */
@ExperimentalKggmlApi
public sealed class LlamaImage : LlamaMedia {
    /**
     * An encoded image file — PNG, JPEG, BMP, GIF (first frame), TGA, PSD, HDR, PIC or PNM, as decoded by
     * libmtmd's bundled `stb_image` — decoded in memory.
     *
     * @property bytes the encoded file contents.
     */
    public class Encoded(public val bytes: ByteArray) : LlamaImage() {
        init {
            require(bytes.isNotEmpty()) { "encoded image bytes must not be empty" }
        }

        /** Content equality: the same bytes. */
        override fun equals(other: Any?): Boolean = other is Encoded && other.bytes.contentEquals(bytes)

        /** Hash of the bytes. */
        override fun hashCode(): Int = bytes.contentHashCode()

        /** The encoded size, without the bytes. */
        override fun toString(): String = "LlamaImage.Encoded(${bytes.size} bytes)"
    }

    /**
     * Raw packed RGB888 pixels, row by row from the top-left: `width * height * 3` bytes.
     *
     * @property width image width in pixels.
     * @property height image height in pixels.
     * @property pixels `width * height * 3` bytes.
     */
    public class Rgb(public val width: Int, public val height: Int, public val pixels: ByteArray) : LlamaImage() {
        init {
            require(width > 0 && height > 0) { "width and height must be > 0, was ${width}x$height" }
            require(pixels.size.toLong() == width.toLong() * height * 3) {
                "pixels must hold width * height * 3 = ${width.toLong() * height * 3} bytes, was ${pixels.size}"
            }
        }

        /** Content equality: the same dimensions and pixels. */
        override fun equals(other: Any?): Boolean =
            other is Rgb && other.width == width && other.height == height && other.pixels.contentEquals(pixels)

        /** Hash of the dimensions and pixels. */
        override fun hashCode(): Int = (pixels.contentHashCode() * 31 + width) * 31 + height

        /** The dimensions, without the pixels. */
        override fun toString(): String = "LlamaImage.Rgb(${width}x$height)"
    }

    /** This image as the bridges pass it (the bytes by reference). */
    internal fun toRawImage(): RawMedia = when (this) {
        is Encoded -> RawMedia(RawMedia.KIND_IMAGE_ENCODED, 0, 0, 0, 0, bytes)
        is Rgb -> RawMedia(RawMedia.KIND_IMAGE_RGB, width, height, 0, 0, pixels)
    }
}

/**
 * Options of one [LlamaEngine.generate] call.
 *
 * Sampling runs `[grammar] -> [repetition penalty] -> top-k -> top-p -> min-p -> temperature -> distribution`,
 * or greedy argmax when [temperature] is `<= 0`. [sampler] adds llama.cpp's other samplers (logit bias, frequency
 * and presence penalties, DRY, XTC, typical-p, top-n-sigma, dynamic temperature, mirostat) and token
 * log-probabilities; its KDoc ([SamplerOptions]) has the full chain order per mode.
 *
 * A generation reads a copy of the collections in these options ([stopSequences],
 * [SamplerOptions.logitBias], [DryOptions.sequenceBreakers]) taken when it is requested, checked again as the
 * constructors check them: a mutable collection changed after construction so that it no longer passes makes
 * [LlamaEngine.generate] (and every other generation call) throw [IllegalArgumentException], and later changes do not
 * affect a running generation.
 *
 * @property maxTokens maximum number of generated tokens, or [UNLIMITED] (until end of generation or a full context).
 * @property temperature sampling temperature (finite); `<= 0` selects greedy (deterministic) decoding.
 * @property topK keep the `k` most likely tokens, `<= 0` disables.
 * @property topP nucleus sampling threshold (finite, `>= 0`), `>= 1` disables.
 * @property minP minimum probability relative to the most likely token (finite, `<= 1`), `<= 0` disables.
 * @property repeatPenalty repetition penalty (finite, `> 0`), `1` disables; values below `0.01` act as `0.01`.
 * @property repeatLastN how many recent tokens the repetition penalty considers.
 * @property seed RNG seed of the final distribution sampler (`0..4294967294`), `null` for a random seed.
 * @property grammar constrains every sampled token (GBNF or JSON schema), `null` for unconstrained text.
 * @property stopSequences generation stops with [StopReason.STOP_SEQUENCE] once the generated text contains one of
 *   these. The token that completed the stop sequence is still emitted.
 * @property addSpecialTokens add BOS/EOS to the prompt as the model's tokenizer requires.
 * @property parseSpecialTokens parse control tokens written as text in the prompt (e.g. chat-template markers).
 * @property renderSpecialTokens render control tokens into [com.donfuldauer.kggml.core.TokenEvent.Token.text].
 * @property reusePromptCache reuse the KV cache of the longest common token prefix between this prompt and the
 *   tokens already in the engine's session (previous prompts, generations, or a restored session), so only the new
 *   suffix is evaluated. `false` clears the session first. Recurrent and hybrid models (Mamba, RWKV, Jamba,
 *   Qwen3.5, ...) keep no per-position state, so they reuse the session only when this prompt extends it (all of it
 *   plus at least one token): a prompt that diverges earlier clears the session and is evaluated whole (#388).
 * @property sampler advanced samplers and log-probability reporting (#298); [SamplerOptions.DEFAULT] keeps the classic
 *   chain above. Experimental: reading it requires `@OptIn(ExperimentalKggmlApi::class)`, and passing it to the
 *   constructor or `copy` uses experimental API. Its [SamplerOptions.mirostat] requires [temperature] `> 0`.
 */
public data class GenerationOptions(
    val maxTokens: Int = 256,
    val temperature: Float = 0.8f,
    val topK: Int = 40,
    val topP: Float = 0.95f,
    val minP: Float = 0.05f,
    val repeatPenalty: Float = 1.0f,
    val repeatLastN: Int = 64,
    val seed: Long? = null,
    val grammar: LlamaGrammar? = null,
    val stopSequences: List<String> = emptyList(),
    val addSpecialTokens: Boolean = true,
    val parseSpecialTokens: Boolean = true,
    val renderSpecialTokens: Boolean = false,
    val reusePromptCache: Boolean = true,
    @IntroducedAt("0.4.0") @property:ExperimentalKggmlApi val sampler: SamplerOptions = SamplerOptions.DEFAULT,
) {
    init {
        require(maxTokens == UNLIMITED || maxTokens >= 1) { "maxTokens must be >= 1 or UNLIMITED (-1), was $maxTokens" }
        require(temperature.isFinite()) { "temperature must be finite, was $temperature" }
        require(topP.isFinite() && topP >= 0f) { "topP must be finite and >= 0, was $topP" }
        require(minP.isFinite() && minP <= 1f) { "minP must be finite and <= 1, was $minP" }
        require(repeatPenalty.isFinite() && repeatPenalty > 0f) { "repeatPenalty must be finite and > 0, was $repeatPenalty" }
        require(repeatLastN >= 0) { "repeatLastN must be >= 0, was $repeatLastN" }
        require(seed == null || seed in 0L..MAX_SEED) { "seed must be in 0..$MAX_SEED or null (random), was $seed" }
        require(stopSequences.none { it.isEmpty() }) { "stopSequences must not contain empty strings" }
        require(!(isGreedy && sampler.mirostat != null)) { "mirostat needs temperature > 0 (greedy decoding was requested)" }
    }

    /** `true` when [temperature] selects greedy decoding. */
    public val isGreedy: Boolean get() = temperature <= 0f

    internal fun toRaw(): RawSamplerParams = sampler.applyTo(
        RawSamplerParams(
            temperature = temperature,
            topK = topK,
            topP = topP,
            minP = minP,
            repeatPenalty = repeatPenalty,
            repeatLastN = repeatLastN,
            seed = (seed ?: RANDOM_SEED).toInt(), // uint32 bits
            grammar = grammar?.gbnf,
            grammarRoot = grammar?.root,
        ),
    )

    /** Constants and factory functions of [GenerationOptions]. */
    public companion object {
        /** [maxTokens] sentinel: no limit other than end of generation or a full context. */
        public const val UNLIMITED: Int = -1

        /** Largest explicit [seed] (`0xFFFFFFFF` is llama.cpp's "random" sentinel). */
        public const val MAX_SEED: Long = 0xFFFFFFFEL

        private const val RANDOM_SEED: Long = 0xFFFFFFFFL

        /** All defaults: 256 tokens, temperature 0.8, top-k 40, top-p 0.95, min-p 0.05, random seed. */
        public val DEFAULT: GenerationOptions = GenerationOptions()

        /** Deterministic greedy decoding. */
        public val GREEDY: GenerationOptions = GenerationOptions(temperature = 0f)
    }
}

/**
 * A copy of these options whose collections ([GenerationOptions.stopSequences] and those of
 * [GenerationOptions.sampler]) are copies, validated again: what a generation reads, so a collection the caller
 * changed after construction can neither bypass the checks of `init` nor change a running generation.
 *
 * @throws IllegalArgumentException if a collection no longer passes them.
 */
internal fun GenerationOptions.snapshot(): GenerationOptions =
    copy(stopSequences = stopSequences.toList(), sampler = sampler.snapshot())

/**
 * A GBNF grammar constraining generation (llama.cpp `llama_sampler_init_grammar`).
 *
 * Build one with [gbnf], [jsonSchema] or [json]. GBNF text is validated by llama.cpp when generation starts;
 * a grammar that does not parse fails the generation with [com.donfuldauer.kggml.core.InvalidInputException].
 *
 * @property gbnf the grammar text.
 * @property root the start symbol.
 */
public class LlamaGrammar private constructor(public val gbnf: String, public val root: String) {
    /** Grammars are equal when their [gbnf] text and [root] symbol are equal. */
    override fun equals(other: Any?): Boolean = other is LlamaGrammar && other.gbnf == gbnf && other.root == root

    /** Hash of [gbnf] and [root], consistent with [equals]. */
    override fun hashCode(): Int = gbnf.hashCode() * 31 + root.hashCode()

    /** The [root] symbol and the grammar length, without the grammar text. */
    override fun toString(): String = "LlamaGrammar(root=$root, gbnf=${gbnf.length} chars)"

    /** Constants and factory functions of [LlamaGrammar]. */
    public companion object {
        /**
         * A raw GBNF grammar starting at [root].
         *
         * @throws IllegalArgumentException if [gbnf] is blank or contains a NUL character, or [root] is not a GBNF rule
         *   name.
         */
        public fun gbnf(gbnf: String, root: String = "root"): LlamaGrammar {
            require(gbnf.isNotBlank()) { "gbnf must not be blank" }
            require('\u0000' !in gbnf) { "gbnf must not contain NUL characters" }
            require(root.isNotEmpty() && root.all { it in 'a'..'z' || it in 'A'..'Z' || it in '0'..'9' || it == '-' }) {
                "root must be a GBNF rule name, was '$root'"
            }
            return LlamaGrammar(gbnf, root)
        }

        /**
         * Constrains output to JSON documents valid against the JSON Schema [schema] (JSON text).
         *
         * Supported: `type` (incl. type arrays), `properties` / `required` (declared order, optional properties may be
         * omitted; every `required` name must be in `properties`), `additionalProperties` on property-less objects,
         * `items` / `prefixItems` / `minItems` / `maxItems`, `minLength` / `maxLength`, `enum`, `const`,
         * `anyOf` / `oneOf`, object `allOf` (components merge `properties`, `required`, `$ref`, nested `allOf` and a
         * boolean `additionalProperties`; the schema holding `allOf` is merged as one of its components), and local
         * `$ref`s into `$defs` / `definitions` (recursion allowed). Objects with `properties` never produce undeclared
         * keys. An array with `prefixItems` has exactly those items (at most `maxItems`), followed by more only when
         * `items` or a larger `minItems` asks for them. Length and item count bounds go up to 2000 (`maxItems`: 1999
         * unless `minItems` is at least 1), the most llama.cpp can repeat. A `type` next to `enum`, `const`, `anyOf` or
         * `oneOf` narrows them. Numeric bounds, `multipleOf` and `format` are not enforced.
         *
         * @throws com.donfuldauer.kggml.core.InvalidInputException if [schema] is not valid JSON or uses an
         *   unsupported keyword that changes the accepted language (e.g. `pattern`, `minProperties` / `maxProperties`,
         *   `uniqueItems: true`, `contains`, `propertyNames`, `dependentRequired`, `unevaluatedProperties`, remote
         *   `$ref`, `$dynamicRef`, `$recursiveRef`, `required` without a matching property schema, `anyOf` / `oneOf` / `enum` /
         *   `const` inside an `allOf` component or next to `allOf`, a property defined differently by two `allOf` components,
         *   `additionalProperties: false` in an `allOf` component that does not declare every merged property,
         *   `properties`, `required` or another restricting keyword next to `$ref`, `anyOf` or `oneOf`): such
         *   keywords are rejected, never ignored.
         */
        public fun jsonSchema(schema: String): LlamaGrammar = LlamaGrammar(JsonSchemaToGbnf.convert(schema), "root")

        /** Constrains output to any JSON object. */
        public fun json(): LlamaGrammar = LlamaGrammar(JsonSchemaToGbnf.convert("""{"type":"object"}"""), "root")
    }
}

/**
 * Static properties of the loaded model.
 *
 * @property description `llama_model_desc()`, e.g. `"llama 7B Q4_K - Medium"`.
 * @property vocabularySize number of tokens in the vocabulary.
 * @property trainContextLength context length the model was trained with (`n_ctx_train`).
 * @property embeddingSize embedding dimension (`n_embd`): the size of [LlamaEngine.embed] vectors.
 * @property layerCount number of transformer layers (`n_layer`), the unit of `BackendConfig.gpuLayers`.
 * @property parameterCount total number of model parameters.
 * @property sizeBytes total size of the model tensors in bytes.
 * @property bosToken beginning-of-sequence token id, `-1` if the vocabulary has none.
 * @property eosToken end-of-sequence token id, `-1` if the vocabulary has none.
 * @property hasEncoder `true` for encoder-decoder models (e.g. T5).
 * @property isReranker `true` if the model has a classification head, so [LlamaEngine.rerank] works: a cross-encoder
 *   reranker, or another text classifier (llama.cpp does not tell them apart). Experimental (#416): reading it requires
 *   `@OptIn(ExperimentalKggmlApi::class)`; passing it to the constructor or `copy` uses experimental API.
 * @property classifierLabels the names of the head's outputs, when the model file has them (e.g. `yes`, `no` for Qwen3
 *   rerankers), otherwise empty. Experimental, like [isReranker].
 */
public data class LlamaModelInfo(
    val description: String,
    val vocabularySize: Int,
    val trainContextLength: Int,
    val embeddingSize: Int,
    val layerCount: Int,
    val parameterCount: Long,
    val sizeBytes: Long,
    val bosToken: Int,
    val eosToken: Int,
    val hasEncoder: Boolean,
    @IntroducedAt("0.7.0") @property:ExperimentalKggmlApi val isReranker: Boolean = false,
    @IntroducedAt("0.7.0") @property:ExperimentalKggmlApi val classifierLabels: List<String> = emptyList(),
)

/**
 * The outcome of [LlamaEngine.generateText].
 *
 * @property text the generated text, the concatenated [com.donfuldauer.kggml.core.TokenEvent.Token.text]s (complete
 *   UTF-8 characters only: an incomplete UTF-8 sequence at the end of the generation reads as U+FFFD).
 * @property tokens ids of the generated tokens, in order.
 * @property stopReason why generation stopped.
 * @property logprobs the log-probabilities of [tokens], index-aligned with it, when they were requested
 *   ([SamplerOptions.topLogprobs] `> 0`), otherwise `null`. Experimental (#298): reading it requires
 *   `@OptIn(ExperimentalKggmlApi::class)`; passing it to the constructor or `copy` uses experimental API.
 * @property timings how long the generation took: prompt and generation speed, time to first token (#413); `null` only
 *   for results built by hand. Experimental, like [logprobs].
 */
public data class GenerationResult(
    val text: String,
    val tokens: IntArray,
    val stopReason: StopReason,
    @IntroducedAt("0.4.0") @property:ExperimentalKggmlApi val logprobs: List<TokenLogprobs>? = null,
    @IntroducedAt("0.6.0") @property:ExperimentalKggmlApi val timings: InferenceTimings? = null,
) {
    /**
     * Results are equal when their [text], [tokens] (by content), [stopReason] and [logprobs] are equal. [timings] are
     * not compared: two runs of the same deterministic generation give equal results.
     */
    override fun equals(other: Any?): Boolean =
        other is GenerationResult && other.text == text && other.tokens.contentEquals(tokens) &&
            other.stopReason == stopReason && other.logprobs == logprobs

    /** Hash of [text], [tokens] (by content), [stopReason] and [logprobs], consistent with [equals]. */
    override fun hashCode(): Int =
        ((text.hashCode() * 31 + tokens.contentHashCode()) * 31 + stopReason.hashCode()) * 31 + logprobs.hashCode()
}

/**
 * Version information of the native llama library.
 *
 * @property moduleVersion Kggml llama module version (`VERSION_NAME` of the build without a `-SNAPSHOT` suffix: for a release,
 *   the Maven artifact version).
 * @property llamaCppVersion pinned upstream llama.cpp release tag, e.g. `"b12816"`.
 * @property llamaCppCommit full upstream llama.cpp commit SHA (see `NOTICE`).
 * @property systemInfo `llama_print_system_info()` (CPU features of this build).
 */
public data class LlamaNativeInfo(
    val moduleVersion: String,
    val llamaCppVersion: String,
    val llamaCppCommit: String,
    val systemInfo: String,
)

/**
 * The outcome of [LlamaEngine.score]: the next-token distribution after each scored prefix, as natural-log
 * probabilities of the raw logits. Row `r` is the distribution at position [firstScored] `+ r` of the scored tokens
 * (after the prefix `tokens[0, firstScored + r)`); the last row predicts the token after the sequence.
 *
 * Experimental: new in 0.3 (#347) for backend accuracy checks; its shape may still change.
 *
 * @property firstScored the position of row 0.
 * @property topK the number of top tokens per row.
 * @property queriesPerRow the number of queried tokens per row.
 */
@ExperimentalKggmlApi
public class TokenScores internal constructor(
    public val firstScored: Int,
    public val topK: Int,
    public val queriesPerRow: Int,
    private val raw: RawScoreResult,
) {
    /** Per row, the log-probability of the token that follows at that position; `NaN` in the last row, which has none. */
    public val tokenLogProbabilities: FloatArray get() = raw.tokenLogProbabilities

    /** The number of rows: `tokens.size - firstScored + 1`. */
    public val rows: Int get() = raw.tokenLogProbabilities.size

    /** The [topK] most likely token ids of [row], most likely first (equal logits: lower id first). */
    public fun topTokens(row: Int): IntArray = raw.topTokens.copyOfRange(checkRow(row) * topK, (row + 1) * topK)

    /** The log-probabilities of [topTokens] of [row], in the same order. */
    public fun topLogProbabilities(row: Int): FloatArray =
        raw.topLogProbabilities.copyOfRange(checkRow(row) * topK, (row + 1) * topK)

    /** The log-probabilities of the tokens queried for [row], in the order they were given. */
    public fun queryLogProbabilities(row: Int): FloatArray =
        raw.queryLogProbabilities.copyOfRange(checkRow(row) * queriesPerRow, (row + 1) * queriesPerRow)

    private fun checkRow(row: Int): Int {
        if (row !in 0 until rows) throw IndexOutOfBoundsException("row $row is not in 0 until $rows")
        return row
    }
}
