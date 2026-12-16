package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.TokenAlternative
import com.donfuldauer.kggml.core.TokenLogprobs
import kotlin.math.abs

/**
 * Additional llama.cpp samplers and log-probability reporting for [GenerationOptions.sampler] (#298). Every option
 * defaults to off, so [DEFAULT] keeps the classic chain of [GenerationOptions].
 *
 * The chain, each stage only when enabled (the GBNF grammar of [GenerationOptions.grammar] is applied before it):
 *
 * - sampling (`temperature > 0`, no [mirostat]): logit bias -> penalties -> DRY -> top-n-sigma -> top-k -> typical ->
 *   top-p -> min-p -> XTC -> temperature (dynamic with [dynamicTemperatureRange]) -> distribution;
 * - [mirostat] (`temperature > 0`): logit bias -> penalties -> DRY -> temperature -> mirostat;
 * - greedy (`temperature <= 0`): logit bias -> penalties -> DRY -> argmax.
 *
 * - The penalties (repeat, [frequencyPenalty], [presencePenalty]) share [GenerationOptions.repeatLastN]'s window,
 *   and they and [dry] apply in every mode (mirostat included, unlike llama.cpp's own sampler).
 * - With [mirostat], top-k, [typicalP], top-p, min-p, [xtc] and [topNSigma] are ignored: mirostat picks its own
 *   cut-off. [xtc], [mirostat] and the distribution use [GenerationOptions.seed].
 * - Greedy decoding stays deterministic: [xtc], [typicalP], [topNSigma], [dynamicTemperatureRange] and the
 *   truncation samplers are ignored; [logitBias], the penalties and [dry] still change the argmax. [mirostat] needs
 *   `temperature > 0`.
 *
 * Experimental: the constructor, every property and the companion members are marked `@ExperimentalKggmlApi` (not
 * the class, which the stable [GenerationOptions] constructor names).
 *
 * @property presencePenalty subtracted once from the logit of every token present in the last
 *   [GenerationOptions.repeatLastN] tokens; `0` = off, negative favours repeats. In `-`[MAX_PENALTY]`..`[MAX_PENALTY].
 * @property frequencyPenalty subtracted per occurrence within the last [GenerationOptions.repeatLastN] tokens; `0` =
 *   off. In `-`[MAX_PENALTY]`..`[MAX_PENALTY].
 * @property logitBias added to the logit of each token id; [Float.NEGATIVE_INFINITY] bans the token, and finite values
 *   are clamped to `±1e4` (already enough to force or exclude a token). If every token ends up banned, the generation
 *   fails with a [NativeFailureException][com.donfuldauer.kggml.core.NativeFailureException]. Keys `>= 0`
 *   (an id beyond the vocabulary ends the generation with an
 *   [InvalidInputException][com.donfuldauer.kggml.core.InvalidInputException]), values neither NaN nor
 *   +infinity. Banning an end-of-generation token while a [GenerationOptions.grammar] is set is rejected the same
 *   way, since the grammar could then never complete.
 * @property dry DRY ("don't repeat yourself") n-gram repetition penalty, `null` = off.
 * @property xtc XTC ("exclude top choices"), `null` = off. Ignored for greedy decoding and with [mirostat].
 * @property typicalP locally typical sampling mass in `(0, 1]`; `1` = off.
 * @property topNSigma keep the tokens within `n` standard deviations of the largest logit; `0` = off, otherwise `> 0`.
 * @property dynamicTemperatureRange dynamic temperature: `temperature ± range`, chosen by the entropy of the
 *   distribution; `0` = off, otherwise `> 0`.
 * @property dynamicTemperatureExponent exponent of the entropy-to-temperature mapping, `> 0`.
 * @property mirostat mirostat replaces the truncation samplers, `null` = off. Requires `temperature > 0`.
 * @property topLogprobs number of most likely alternatives reported with every generated token, in
 *   `0..`[MAX_TOP_LOGPROBS]; `0` = no log-probabilities. With `n > 0`, every
 *   [TokenEvent.Token][com.donfuldauer.kggml.core.TokenEvent.Token] carries
 *   [logprobs][com.donfuldauer.kggml.core.TokenEvent.Token.logprobs] with `n` alternatives (fewer if the vocabulary is
 *   smaller), natural-log probabilities under the model's raw distribution (see
 *   [TokenLogprobs][com.donfuldauer.kggml.core.TokenLogprobs]), and [GenerationResult.logprobs] collects them.
 */
public data class SamplerOptions @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi val presencePenalty: Float = 0f,
    @property:ExperimentalKggmlApi val frequencyPenalty: Float = 0f,
    @property:ExperimentalKggmlApi val logitBias: Map<Int, Float> = emptyMap(),
    @property:ExperimentalKggmlApi val dry: DryOptions? = null,
    @property:ExperimentalKggmlApi val xtc: XtcOptions? = null,
    @property:ExperimentalKggmlApi val typicalP: Float = 1f,
    @property:ExperimentalKggmlApi val topNSigma: Float = 0f,
    @property:ExperimentalKggmlApi val dynamicTemperatureRange: Float = 0f,
    @property:ExperimentalKggmlApi val dynamicTemperatureExponent: Float = 1f,
    @property:ExperimentalKggmlApi val mirostat: Mirostat? = null,
    @property:ExperimentalKggmlApi val topLogprobs: Int = 0,
) {
    init {
        require(presencePenalty.isFinite() && abs(presencePenalty) <= MAX_PENALTY) {
            "presencePenalty must be in -$MAX_PENALTY..$MAX_PENALTY, was $presencePenalty"
        }
        require(frequencyPenalty.isFinite() && abs(frequencyPenalty) <= MAX_PENALTY) {
            "frequencyPenalty must be in -$MAX_PENALTY..$MAX_PENALTY, was $frequencyPenalty"
        }
        logitBias.forEach { (token, bias) ->
            require(token >= 0) { "logitBias token ids must be >= 0, was $token" }
            require(!bias.isNaN() && bias != Float.POSITIVE_INFINITY) {
                "logitBias of token $token must be neither NaN nor +infinity, was $bias"
            }
        }
        require(typicalP.isFinite() && typicalP > 0f && typicalP <= 1f) { "typicalP must be in (0, 1], was $typicalP" }
        require(topNSigma.isFinite() && topNSigma >= 0f) { "topNSigma must be 0 (off) or > 0, was $topNSigma" }
        require(dynamicTemperatureRange.isFinite() && dynamicTemperatureRange >= 0f) {
            "dynamicTemperatureRange must be 0 (off) or > 0, was $dynamicTemperatureRange"
        }
        require(dynamicTemperatureExponent.isFinite() && dynamicTemperatureExponent > 0f) {
            "dynamicTemperatureExponent must be > 0, was $dynamicTemperatureExponent"
        }
        require(topLogprobs in 0..MAX_TOP_LOGPROBS) { "topLogprobs must be in 0..$MAX_TOP_LOGPROBS, was $topLogprobs" }
    }

    /** Constants and defaults of [SamplerOptions]. */
    public companion object {
        /** Largest magnitude of [presencePenalty] and [frequencyPenalty]. */
        @ExperimentalKggmlApi
        public const val MAX_PENALTY: Float = 100f

        /** Largest [topLogprobs]. */
        @ExperimentalKggmlApi
        public const val MAX_TOP_LOGPROBS: Int = 20

        /** Every option off: the classic chain, no log-probabilities. */
        @ExperimentalKggmlApi
        public val DEFAULT: SamplerOptions = SamplerOptions()
    }
}

/**
 * DRY ("don't repeat yourself") repetition penalty (llama.cpp `llama_sampler_init_dry`; defaults are llama.cpp's):
 * a token that would extend a sequence already seen in the last [penaltyLastN] tokens beyond [allowedLength] tokens
 * is penalized by `multiplier * base ^ (length - allowedLength)`. Sequences never extend across a [sequenceBreakers]
 * string.
 *
 * Experimental (#298).
 *
 * @property multiplier penalty multiplier, `> 0`, finite.
 * @property base penalty base, `>= 1`, finite.
 * @property allowedLength longest repetition that is not penalized, `>= 0`.
 * @property penaltyLastN how many recent tokens are scanned for repetitions, `>= 1`. The prompt's last tokens count.
 * @property sequenceBreakers strings that end a repeated sequence: at most
 *   [MAX_SEQUENCE_BREAKERS], distinct, non-empty, without NUL characters, at most [MAX_SEQUENCE_BREAKER_BYTES]
 *   UTF-8 bytes each.
 */
@ExperimentalKggmlApi
public data class DryOptions(
    val multiplier: Float,
    val base: Float = 1.75f,
    val allowedLength: Int = 2,
    val penaltyLastN: Int = 64,
    val sequenceBreakers: List<String> = DEFAULT_SEQUENCE_BREAKERS,
) {
    init {
        require(multiplier.isFinite() && multiplier > 0f) { "multiplier must be > 0, was $multiplier" }
        require(base.isFinite() && base >= 1f) { "base must be >= 1, was $base" }
        require(allowedLength >= 0) { "allowedLength must be >= 0, was $allowedLength" }
        require(penaltyLastN >= 1) { "penaltyLastN must be >= 1, was $penaltyLastN" }
        require(sequenceBreakers.size <= MAX_SEQUENCE_BREAKERS) {
            "at most $MAX_SEQUENCE_BREAKERS sequenceBreakers, was ${sequenceBreakers.size}"
        }
        require(sequenceBreakers.toSet().size == sequenceBreakers.size) { "sequenceBreakers must be distinct" }
        sequenceBreakers.forEach { breaker ->
            require(breaker.isNotEmpty() && '\u0000' !in breaker) {
                "sequenceBreakers must be non-empty and contain no NUL character"
            }
            require(breaker.encodeToByteArray().size <= MAX_SEQUENCE_BREAKER_BYTES) {
                "sequence breaker '$breaker' is longer than $MAX_SEQUENCE_BREAKER_BYTES UTF-8 bytes"
            }
        }
    }

    /** Constants of [DryOptions]. */
    public companion object {
        /** llama.cpp's default breakers: newline, colon, double quote and asterisk. */
        public val DEFAULT_SEQUENCE_BREAKERS: List<String> = listOf("\n", ":", "\"", "*")

        /** Most [sequenceBreakers] llama.cpp uses (`LLAMA_DRY_MAX_SEQ_BREAKERS`). */
        public const val MAX_SEQUENCE_BREAKERS: Int = 64

        /** Longest sequence breaker in UTF-8 bytes (llama.cpp truncates longer ones). */
        public const val MAX_SEQUENCE_BREAKER_BYTES: Int = 40
    }
}

/**
 * XTC ("exclude top choices", llama.cpp `llama_sampler_init_xtc`): with [probability], removes every token whose
 * probability is at least [threshold] except the least likely of them, steering away from the most predictable
 * continuations. Ignored for greedy decoding and with [SamplerOptions.mirostat].
 *
 * Experimental (#298).
 *
 * @property probability chance that XTC applies to a token, in `(0, 1]`.
 * @property threshold minimum probability of the removed tokens, in `(0, 0.5]`.
 */
@ExperimentalKggmlApi
public data class XtcOptions(
    val probability: Float,
    val threshold: Float = 0.1f,
) {
    init {
        require(probability.isFinite() && probability > 0f && probability <= 1f) {
            "probability must be in (0, 1], was $probability"
        }
        require(threshold.isFinite() && threshold > 0f && threshold <= MAX_THRESHOLD) {
            "threshold must be in (0, $MAX_THRESHOLD], was $threshold"
        }
    }

    /** Constants of [XtcOptions]. */
    public companion object {
        /** Largest [threshold] (llama.cpp disables XTC above it). */
        public const val MAX_THRESHOLD: Float = 0.5f
    }
}

/**
 * Mirostat (llama.cpp `llama_sampler_init_mirostat` / `_v2`): adapts the truncation to keep the surprise of the
 * generated text close to [tau]. Requires `temperature > 0`; replaces top-k, typical-p, top-p, min-p, XTC and
 * top-n-sigma.
 *
 * Experimental (#298).
 *
 * @property tau target surprise (cross-entropy), `> 0`.
 * @property eta learning rate, `> 0`.
 */
@ExperimentalKggmlApi
public sealed class Mirostat {
    public abstract val tau: Float
    public abstract val eta: Float

    /** Checks [tau] and [eta]; called by the subclasses' initializers. */
    internal fun validate() {
        require(tau.isFinite() && tau > 0f) { "tau must be > 0, was $tau" }
        require(eta.isFinite() && eta > 0f) { "eta must be > 0, was $eta" }
    }

    /**
     * Mirostat 1.0 (estimates the Zipf exponent from the 100 most likely tokens).
     *
     * @property tau target surprise, `> 0`.
     * @property eta learning rate, `> 0`.
     */
    public data class V1(override val tau: Float = 5f, override val eta: Float = 0.1f) : Mirostat() {
        init {
            validate()
        }
    }

    /**
     * Mirostat 2.0.
     *
     * @property tau target surprise, `> 0`.
     * @property eta learning rate, `> 0`.
     */
    public data class V2(override val tau: Float = 5f, override val eta: Float = 0.1f) : Mirostat() {
        init {
            validate()
        }
    }
}

/**
 * A copy of these options whose collections ([SamplerOptions.logitBias], [DryOptions.sequenceBreakers]) are copies,
 * validated again: a collection the caller changed after construction cannot bypass the checks of `init`.
 *
 * @throws IllegalArgumentException if a collection no longer passes them.
 */
internal fun SamplerOptions.snapshot(): SamplerOptions =
    copy(logitBias = logitBias.toMap(), dry = dry?.let { it.copy(sequenceBreakers = it.sequenceBreakers.toList()) })

/** Fills the #298 fields of [base] (the classic options already set) from these options. */
internal fun SamplerOptions.applyTo(base: RawSamplerParams): RawSamplerParams = base.copy(
    frequencyPenalty = frequencyPenalty,
    presencePenalty = presencePenalty,
    logitBias = logitBias,
    dryMultiplier = dry?.multiplier ?: 0f,
    dryBase = dry?.base ?: base.dryBase,
    dryAllowedLength = dry?.allowedLength ?: base.dryAllowedLength,
    dryPenaltyLastN = dry?.penaltyLastN ?: base.dryPenaltyLastN,
    drySequenceBreakers = dry?.sequenceBreakers,
    xtcProbability = xtc?.probability ?: 0f,
    xtcThreshold = xtc?.threshold ?: base.xtcThreshold,
    typicalP = typicalP,
    topNSigma = topNSigma,
    dynamicTemperatureRange = dynamicTemperatureRange,
    dynamicTemperatureExponent = dynamicTemperatureExponent,
    mirostat = when (mirostat) {
        null -> RawSamplerParams.MIROSTAT_OFF
        is Mirostat.V1 -> RawSamplerParams.MIROSTAT_V1
        is Mirostat.V2 -> RawSamplerParams.MIROSTAT_V2
    },
    mirostatTau = mirostat?.tau ?: base.mirostatTau,
    mirostatEta = mirostat?.eta ?: base.mirostatEta,
    topLogprobs = topLogprobs,
)

/** `true` when a history-based sampler (repeat / frequency / presence penalties) reads [GenerationOptions.repeatLastN]. */
internal val GenerationOptions.penaltiesEnabled: Boolean
    get() = repeatLastN != 0 && (repeatPenalty != 1f || sampler.frequencyPenalty != 0f || sampler.presencePenalty != 0f)

/**
 * How many of the prompt's last tokens the sampler's history needs (#298, Decision 3): [GenerationOptions.repeatLastN]
 * when a penalty is on, [DryOptions.penaltyLastN] when DRY is on, the larger of both, `0` when neither is.
 */
internal val GenerationOptions.promptHistoryLength: Int
    get() = maxOf(if (penaltiesEnabled) repeatLastN else 0, sampler.dry?.penaltyLastN ?: 0)

/**
 * Reads the log-probabilities of the sample a sampler just took (#298) and decodes the alternatives' pieces through a
 * cache by token id (plain and with special tokens rendered), so steady-state generation costs one extra bridge call
 * per token. Used on the engine thread only.
 */
internal class LogprobReader {
    private val pieces = arrayOf(HashMap<Int, String>(), HashMap<Int, String>())

    /** The log-probabilities of sample [record] of the last sampling call, with [options]' alternatives count. */
    fun read(bridge: NativeLlamaBridge, model: Long, sampler: Long, options: GenerationOptions, record: Int = 0): TokenLogprobs {
        val renderSpecial = options.renderSpecialTokens
        val raw = bridge.samplerLogprobs(sampler, record, options.sampler.topLogprobs)
        bridge.check(raw.status, "kggml_llama_sampler_get_logprobs")
        val cache = pieces[if (renderSpecial) 1 else 0]
        val top = List(raw.count) { i ->
            val id = raw.tokens[i]
            TokenAlternative(id, cache.getOrPut(id) { bridge.piece(model, id, renderSpecial).decodeToString() }, raw.logprobs[i])
        }
        return TokenLogprobs(raw.logprob, top)
    }

    /** [read] of sample [record] of the last sampling call when [options] asks for log-probabilities, otherwise `null`. */
    fun readIfRequested(
        bridge: NativeLlamaBridge,
        model: Long,
        sampler: Long,
        options: GenerationOptions,
        record: Int = 0,
    ): TokenLogprobs? =
        if (options.sampler.topLogprobs > 0) read(bridge, model, sampler, options, record) else null

    fun clear() = pieces.forEach { it.clear() }
}

/**
 * Starts the penalties' and DRY's history of [sampler] with the last [GenerationOptions.promptHistoryLength] tokens
 * of [promptTokens] (#298, Decision 3), in one bridge call, outside the grammar.
 */
internal fun acceptPromptHistory(bridge: NativeLlamaBridge, sampler: Long, promptTokens: IntArray, options: GenerationOptions) {
    val history = minOf(options.promptHistoryLength, promptTokens.size)
    if (history > 0) {
        bridge.check(
            bridge.samplerAcceptTokens(sampler, promptTokens, promptTokens.size - history, history, false),
            "kggml_llama_sampler_accept_tokens",
        )
    }
}
