package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceTimings
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.core.TranscriptionWord
import com.donfuldauer.kggml.whisper.streaming.VadConfig
import com.donfuldauer.kggml.whisper.streaming.WindowFloor

/**
 * Construction-time options of a [WhisperEngine] that are specific to Whisper (the compute configuration
 * itself is a [com.donfuldauer.kggml.core.BackendConfig]).
 *
 * @property gpuDevice ggml GPU device index used by accelerated backends.
 * @property allowBackendFallback when `true` (default), an unavailable requested backend falls back along
 *   [ComputeBackend.fallback] (CoreML → Metal → CPU, Vulkan → CPU); when `false`, it fails with
 *   [com.donfuldauer.kggml.core.BackendUnavailableException]. A GPU backend counts as unavailable when it fails the
 *   load-time warm-up (1 s of silence encoded on it), e.g. a compute pipeline the GPU driver cannot build, or
 *   cannot allocate the model's weights or state (device memory exhausted, a model too large for the GPU). A weight
 *   allocation that fails on the CPU throws [com.donfuldauer.kggml.core.OutOfMemoryException].
 * @property alignmentHeads [WhisperAlignmentHeads.NONE] (default) or the cross-attention heads whisper.cpp aligns
 *   tokens to audio with (dynamic time warping, DTW). With heads, [TimestampOptions] times come from DTW, which is more
 *   accurate than the default heuristic but needs flash attention off (about 2x slower on mobile CPUs):
 *   `BackendConfig.useFlashAttention` then defaults to `false`, and an explicit `true` throws
 *   [IllegalArgumentException] from the [WhisperEngine] factory. A preset that does not fit the model throws
 *   [com.donfuldauer.kggml.core.InvalidInputException] when the model loads. Experimental: word timing and its data
 *   model may change (#303). Reading it requires `@OptIn(ExperimentalKggmlApi::class)`; passing it to the
 *   constructor or to `copy` uses experimental API too.
 * @property vadModelPath path of a Silero voice-activity-detection model in whisper.cpp's ggml format (e.g.
 *   `ggml-silero-v6.2.0.bin`), or `null` (default). It enables [TranscriptionOptions.vad], [WhisperEngine.detectSpeech]
 *   and [com.donfuldauer.kggml.whisper.streaming.VadDetector.Silero]. The model is loaded on the CPU when the engine is
 *   created (whisper.cpp always runs its VAD on the CPU, whatever the engine's backend), so a missing or invalid file
 *   fails the [WhisperEngine] factory with [com.donfuldauer.kggml.core.ModelLoadException]. It stays loaded across
 *   [WhisperEngine.reinitialize]. Experimental: VAD options and results may change (#302). Reading it requires
 *   `@OptIn(ExperimentalKggmlApi::class)`; passing it to the constructor or to `copy` uses experimental API too.
 */
public data class WhisperEngineOptions(
    val gpuDevice: Int = 0,
    val allowBackendFallback: Boolean = true,
    @IntroducedAt("0.4.0") @property:ExperimentalKggmlApi
    val alignmentHeads: WhisperAlignmentHeads = WhisperAlignmentHeads.NONE,
    @IntroducedAt("0.5.0") @property:ExperimentalKggmlApi
    val vadModelPath: String? = null,
) {
    init {
        require(gpuDevice >= 0) { "gpuDevice must be >= 0, was $gpuDevice" }
        require(vadModelPath == null || vadModelPath.isNotBlank()) { "vadModelPath must be null or non-blank" }
        require(vadModelPath == null || '\u0000' !in vadModelPath) { "vadModelPath must not contain NUL characters" }
    }
}

/**
 * Per-call decoding options of [WhisperEngine.transcribe].
 *
 * @property language a language code (e.g. `"en"`, `"de"`; whisper's codes, see [WhisperEngine.supportedLanguages]) or
 *   whisper's English name (`"german"`), case-insensitively; `"auto"` to detect it; or `null` for the model default
 *   (auto-detection on multilingual models, English on English-only ones). The language is checked against the loaded
 *   model when the call is made, before any audio is processed: an unknown language, one the model has no token for
 *   (`"yue"` on a model before large-v3) and, on an English-only (`.en`) model, any language but English throw
 *   [com.donfuldauer.kggml.core.InvalidInputException]. (Until 0.3, an English-only model silently transcribed such
 *   calls as English.) `"auto"` on an English-only model means English. The language used is reported in
 *   [TranscriptionResult.language].
 * @property translate translate the speech to English (whisper's translate task) instead of transcribing it in the
 *   spoken language. Needs a multilingual model: on an English-only (`.en`) model ([WhisperEngine.isMultilingual]
 *   `false`) the call throws [com.donfuldauer.kggml.core.InvalidInputException] before any audio is processed. (Until
 *   0.4, such calls silently returned an English transcript.) Some multilingual-vocabulary models were not trained to
 *   translate and translate poorly or not at all: `large-v3-turbo` (trained without translation data) and the
 *   distil-whisper models (`distil-large-v3`, `distil-large-v3.5`; trained on English only). They are not rejected,
 *   since the model file does not record how it was trained; use the original multilingual models (`tiny` … `large-v3`)
 *   for translation.
 * @property initialPrompt optional decoder prompt (vocabulary hints, previous text); no NUL characters.
 * @property noContext do not carry decoder text context over from the previous call on this engine.
 * @property singleSegment force a single output segment (useful for short streaming slices).
 * @property noTimestamps do not decode timestamp tokens (segment times are then coarse).
 * @property maxTokens maximum tokens per segment, `0` for no limit.
 * @property temperature initial sampling temperature, `0` for greedy decoding; finite. Above `1.0` there is no
 *   temperature fallback: the audio is decoded once at that temperature.
 * @property temperatureIncrement temperature fallback increment, finite; `0` disables temperature fallback. A decode
 *   that fails the [entropyThreshold] or [logProbThreshold] test is retried at `temperature + temperatureIncrement`,
 *   and so on up to `1.0`. A non-zero increment below `0.01` is raised to `0.01`.
 * @property decoding decoding strategy: [WhisperDecoding.Greedy] (default, best of 5 on temperature fallback) or
 *   [WhisperDecoding.BeamSearch]. More decoders cost decode time and KV-cache memory (see [WhisperDecoding]); a KV
 *   cache that cannot be allocated throws [com.donfuldauer.kggml.core.OutOfMemoryException] and the engine stays
 *   usable (see [WhisperDecoding]). Experimental: decoding options may change. Reading it requires `@OptIn(ExperimentalKggmlApi::class)`;
 *   passing it to the constructor or to `copy` uses experimental API too.
 * @property noSpeechThreshold in `0..1`, default `0.6`: a segment whose no-speech probability is above this while its
 *   average token log-probability is below [logProbThreshold] is treated as silence: its text is dropped and not
 *   carried over as context, and its low log-probability does not trigger a temperature fallback (an
 *   [entropyThreshold] repetition failure still does). Experimental: decoding options may change.
 * @property entropyThreshold finite and `>= 0`, default `2.4`: a decode longer than 32 tokens whose token entropy is
 *   below this is a repetition loop and triggers a temperature fallback. Experimental: decoding options may change.
 * @property logProbThreshold `<= 0`, default `-1`: a decode whose average token log-probability is below this triggers
 *   a temperature fallback (unless the segment is no-speech, see [noSpeechThreshold]); [Float.NEGATIVE_INFINITY]
 *   disables the test. Experimental: decoding options may change.
 * @property suppressBlank suppress blank outputs at the start of a segment (default `true`). Experimental: decoding
 *   options may change.
 * @property suppressNonSpeechTokens suppress non-speech tokens such as music notes, symbols and speaker tags (OpenAI's
 *   `suppress_tokens = "-1"`, default `false`). Experimental: decoding options may change.
 * @property timestamps `null` (default) or word- and token-level timing: [WhisperSegment.words] /
 *   [com.donfuldauer.kggml.core.TranscriptionEvent.CommittedSegment.words] and [WhisperSegment.tokens]. Needs
 *   [noTimestamps] `false`. Experimental: word timing and its data model may change (#303). Reading it requires
 *   `@OptIn(ExperimentalKggmlApi::class)`; passing it to the constructor or to `copy` uses experimental API too.
 * @property encoderWindow how much audio the encoder processes per decode: [WhisperEncoderWindow.Full] (default, the
 *   model's 30 s window) or [WhisperEncoderWindow.FitAudio] (a window fitted to the call's audio, much cheaper for short
 *   input such as streaming turns; see [WhisperEncoderWindow] for its accuracy trade-off). Experimental: the encoder
 *   window option may change (#399). Reading it requires `@OptIn(ExperimentalKggmlApi::class)`; passing it to the
 *   constructor or to `copy` uses experimental API too.
 * @property vad `null` (default) or Silero voice activity detection before decoding ([SileroVadOptions]; the engine
 *   needs [WhisperEngineOptions.vadModelPath], otherwise [WhisperEngine.transcribe] throws [IllegalArgumentException]).
 *   Only the detected speech is decoded: long recordings with much silence get faster, and Whisper's hallucinations on
 *   silence and noise ("Thank you.", repeated phrases) mostly go away. Every segment, word and token time is mapped back
 *   to the input, and [TranscriptionResult.speechRegions] reports what was decoded; input without speech gives no
 *   segments. `"auto"` language detection runs on the detected speech. Not for [StreamingOptions.transcription]
 *   (streams segment turns with [com.donfuldauer.kggml.whisper.streaming.VadConfig.detector]). Experimental: VAD
 *   options and results may change (#302). Reading it requires `@OptIn(ExperimentalKggmlApi::class)`; passing it to the
 *   constructor or to `copy` uses experimental API too.
 */
public data class TranscriptionOptions(
    val language: String? = null,
    val translate: Boolean = false,
    val initialPrompt: String? = null,
    val noContext: Boolean = true,
    val singleSegment: Boolean = false,
    val noTimestamps: Boolean = false,
    val maxTokens: Int = 0,
    val temperature: Float = 0f,
    val temperatureIncrement: Float = 0.2f,
    @property:ExperimentalKggmlApi
    val decoding: WhisperDecoding = WhisperDecoding.Greedy(),
    @property:ExperimentalKggmlApi
    val noSpeechThreshold: Float = 0.6f,
    @property:ExperimentalKggmlApi
    val entropyThreshold: Float = 2.4f,
    @property:ExperimentalKggmlApi
    val logProbThreshold: Float = -1f,
    @property:ExperimentalKggmlApi
    val suppressBlank: Boolean = true,
    @property:ExperimentalKggmlApi
    val suppressNonSpeechTokens: Boolean = false,
    @property:ExperimentalKggmlApi
    val timestamps: TimestampOptions? = null,
    @IntroducedAt("0.5.0") @property:ExperimentalKggmlApi
    val encoderWindow: WhisperEncoderWindow = WhisperEncoderWindow.Full,
    @IntroducedAt("0.5.0") @property:ExperimentalKggmlApi
    val vad: SileroVadOptions? = null,
) {
    init {
        require(maxTokens >= 0) { "maxTokens must be >= 0, was $maxTokens" }
        require(temperature >= 0f && temperature.isFinite()) { "temperature must be finite and >= 0, was $temperature" }
        require(temperatureIncrement >= 0f && temperatureIncrement.isFinite()) {
            "temperatureIncrement must be finite and >= 0, was $temperatureIncrement"
        }
        require(language == null || language.isNotBlank()) { "language must be null or non-blank" }
        // Native code reads both as C strings: an embedded NUL would silently cut them short.
        require(language == null || '\u0000' !in language) { "language must not contain NUL characters" }
        require(initialPrompt == null || '\u0000' !in initialPrompt) { "initialPrompt must not contain NUL characters" }
        require(noSpeechThreshold in 0f..1f) { "noSpeechThreshold must be in 0..1, was $noSpeechThreshold" }
        require(entropyThreshold.isFinite() && entropyThreshold >= 0f) {
            "entropyThreshold must be finite and >= 0, was $entropyThreshold"
        }
        require(!logProbThreshold.isNaN() && logProbThreshold <= 0f) {
            "logProbThreshold must be <= 0 (or NEGATIVE_INFINITY), was $logProbThreshold"
        }
        require(timestamps == null || !noTimestamps) { "timestamps needs noTimestamps = false" }
    }

    /**
     * The v0.3.0 constructor, kept for binary compatibility with code compiled against it; new code uses the primary
     * constructor (same parameters, same defaults).
     */
    @Deprecated("Binary compatibility with v0.3.0", level = DeprecationLevel.HIDDEN)
    public constructor(
        language: String? = null,
        translate: Boolean = false,
        initialPrompt: String? = null,
        noContext: Boolean = true,
        singleSegment: Boolean = false,
        noTimestamps: Boolean = false,
        maxTokens: Int = 0,
        temperature: Float = 0f,
        temperatureIncrement: Float = 0.2f,
    ) : this(
        language = language,
        translate = translate,
        initialPrompt = initialPrompt,
        noContext = noContext,
        singleSegment = singleSegment,
        noTimestamps = noTimestamps,
        maxTokens = maxTokens,
        temperature = temperature,
        temperatureIncrement = temperatureIncrement,
        decoding = WhisperDecoding.Greedy(),
    )

    /** Constants and factory functions of [TranscriptionOptions]. */
    public companion object {
        /**
         * Model-default language, no translation, greedy decoding (best of 5 on fallback) with temperature fallback.
         */
        public val DEFAULT: TranscriptionOptions = TranscriptionOptions()
    }
}

/**
 * Silero voice activity detection parameters (#302): whisper.cpp's `whisper_vad_params`, with its defaults and the units
 * made explicit. Used by [TranscriptionOptions.vad] and [WhisperEngine.detectSpeech].
 *
 * Experimental: VAD options and results may change. The constructor and the properties are marked
 * `@ExperimentalKggmlApi` (not the class, which the stable [TranscriptionOptions] constructor names).
 *
 * @property threshold speech probability threshold, in the open interval `(0, 1)`. Speech ends when the probability
 *   drops below `max(threshold - 0.15, 0.01)`.
 * @property minSpeechMs speech shorter than this is discarded, `>= 0`.
 * @property minSilenceMs silence shorter than this does not end a speech region, `>= 0`.
 * @property maxSpeechSeconds a segmentation setting, in whole seconds (whisper.cpp truncates to whole seconds); `0` =
 *   unlimited: speech running longer is split, at a silence where there is one. It does not bound the returned
 *   regions: neighbouring pieces less than 200 ms apart are merged again, so a region can still be longer.
 * @property speechPadMs padding added before and after each region, `>= 0`.
 * @property overlapMs audio after each region (except the last) that a transcription keeps when it splices the speech
 *   together, so word ends are not cut off, `>= 0`; it never reaches past the next region's end.
 */
public data class SileroVadOptions @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi val threshold: Float = 0.5f,
    @property:ExperimentalKggmlApi val minSpeechMs: Int = 250,
    @property:ExperimentalKggmlApi val minSilenceMs: Int = 100,
    @property:ExperimentalKggmlApi val maxSpeechSeconds: Int = 0,
    @property:ExperimentalKggmlApi val speechPadMs: Int = 30,
    @property:ExperimentalKggmlApi val overlapMs: Int = 100,
) {
    init {
        require(threshold > 0f && threshold < 1f) { "threshold must be in (0, 1), was $threshold" }
        require(minSpeechMs in 0..MAX_MS) { "minSpeechMs must be in 0..$MAX_MS, was $minSpeechMs" }
        require(minSilenceMs in 0..MAX_MS) { "minSilenceMs must be in 0..$MAX_MS, was $minSilenceMs" }
        require(maxSpeechSeconds >= 0) { "maxSpeechSeconds must be >= 0, was $maxSpeechSeconds" }
        require(speechPadMs in 0..MAX_MS) { "speechPadMs must be in 0..$MAX_MS, was $speechPadMs" }
        require(overlapMs in 0..MAX_MS) { "overlapMs must be in 0..$MAX_MS, was $overlapMs" }
    }

    private companion object {
        /** whisper.cpp converts these to 16 kHz sample counts in an `int`. */
        const val MAX_MS = Int.MAX_VALUE / WhisperEngine.SAMPLE_RATE
    }
}

/**
 * A region of detected speech (#302), in milliseconds from the start of the input: [WhisperEngine.detectSpeech] and
 * [TranscriptionResult.speechRegions].
 *
 * Experimental: VAD options and results may change. The constructor and the properties are marked
 * `@ExperimentalKggmlApi` (not the class, which the stable [TranscriptionResult] constructor names).
 *
 * @property startMs start, `>= 0`.
 * @property endMs end, `>= startMs`.
 */
public data class SpeechRegion @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi val startMs: Long,
    @property:ExperimentalKggmlApi val endMs: Long,
) {
    init {
        require(startMs >= 0) { "startMs must be >= 0, was $startMs" }
        require(endMs >= startMs) { "endMs must be >= startMs, was $endMs < $startMs" }
    }
}

/**
 * Word- and token-level timing of a transcription ([TranscriptionOptions.timestamps], #303).
 *
 * Token times come from whisper.cpp's token timestamps (`whisper_full_params.token_timestamps`: timestamp-token
 * probabilities refined by the signal energy), or from DTW when the engine was loaded with
 * [WhisperEngineOptions.alignmentHeads]. Words are built from tokens: a token starting with a space starts a word,
 * in scripts written without spaces (Chinese, Japanese, Thai, Lao, Tibetan, Myanmar, Khmer) every token does, and
 * punctuation joins the word it belongs to.
 *
 * Experimental: word timing and its data model may change. The constructor and the properties are marked
 * `@ExperimentalKggmlApi` (not the class, which the stable [TranscriptionOptions] constructor names).
 *
 * @property words fill [WhisperSegment.words] and [com.donfuldauer.kggml.core.TranscriptionEvent.CommittedSegment.words].
 * @property tokens fill [WhisperSegment.tokens] ([WhisperEngine.transcribe] only; streams carry no tokens).
 * @property timestampTokenThreshold `whisper_full_params.thold_pt`, in `0..1`: the probability a timestamp token needs
 *   to set a token's time.
 * @property timestampTokenSumThreshold `whisper_full_params.thold_ptsum`, in `0..1`: the same for the sum of all
 *   timestamp-token probabilities.
 * @property maxSegmentChars `whisper_full_params.max_len`, `>= 0` (`0` = no limit): re-split segments to at most this
 *   many characters, a soft limit: segments are only split between tokens, so a single longer token stays whole, and
 *   with [splitOnWord] only before a word, so a longer word made of several tokens stays whole too.
 * @property splitOnWord `whisper_full_params.split_on_word`: with [maxSegmentChars], split at word rather than token
 *   boundaries.
 */
public data class TimestampOptions @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi val words: Boolean = true,
    @property:ExperimentalKggmlApi val tokens: Boolean = false,
    @property:ExperimentalKggmlApi val timestampTokenThreshold: Float = 0.01f,
    @property:ExperimentalKggmlApi val timestampTokenSumThreshold: Float = 0.01f,
    @property:ExperimentalKggmlApi val maxSegmentChars: Int = 0,
    @property:ExperimentalKggmlApi val splitOnWord: Boolean = true,
) {
    init {
        require(timestampTokenThreshold in 0f..1f) {
            "timestampTokenThreshold must be in 0..1, was $timestampTokenThreshold"
        }
        require(timestampTokenSumThreshold in 0f..1f) {
            "timestampTokenSumThreshold must be in 0..1, was $timestampTokenSumThreshold"
        }
        require(maxSegmentChars >= 0) { "maxSegmentChars must be >= 0, was $maxSegmentChars" }
    }
}

/**
 * One decoded text token of a segment ([TimestampOptions.tokens], #303). Special tokens (end of text, task and
 * language markers, timestamps) are never included.
 *
 * Experimental: word timing and its data model may change. The constructor and the properties are marked
 * `@ExperimentalKggmlApi` (not the class, which the stable [WhisperSegment] constructor names).
 *
 * @property id vocabulary id.
 * @property text the token's piece decoded as UTF-8, leniently: a piece holding part of a multi-byte character decodes
 *   to U+FFFD ([WhisperSegment.words] join such pieces before decoding).
 * @property startMs start, in milliseconds from the start of the transcribed buffer: from DTW when the engine has
 *   [WhisperEngineOptions.alignmentHeads] and DTW timed the token, otherwise from token timestamps; within the
 *   segment.
 * @property endMs end (`>= startMs`).
 * @property probability the token's probability, in `0..1`.
 * @property logProbability its natural-log probability (`<= 0`).
 */
public data class WhisperToken @ExperimentalKggmlApi constructor(
    @property:ExperimentalKggmlApi val id: Int,
    @property:ExperimentalKggmlApi val text: String,
    @property:ExperimentalKggmlApi val startMs: Long,
    @property:ExperimentalKggmlApi val endMs: Long,
    @property:ExperimentalKggmlApi val probability: Float,
    @property:ExperimentalKggmlApi val logProbability: Float,
)

/**
 * Cross-attention heads whisper.cpp aligns tokens to audio with (DTW token timestamps, [WhisperEngineOptions.alignmentHeads],
 * #303): [NONE] (no DTW), [AUTO] or the preset of one released Whisper model family. Experimental: every entry is
 * marked `@ExperimentalKggmlApi` (not the enum, which the stable [WhisperEngineOptions] constructor names).
 */
public enum class WhisperAlignmentHeads {
    /** No DTW (default): token times come from the timestamp-token heuristic, and flash attention can stay on. */
    @ExperimentalKggmlApi
    NONE,

    /**
     * The preset of the model's family, read from its header (`large-v1` and `large-v2` have the same shape: `AUTO`
     * picks `large-v2`). Any other model (distilled or fine-tuned with another shape) uses every head of the top half of
     * its decoder layers, OpenAI's default for checkpoints without alignment heads.
     */
    @ExperimentalKggmlApi
    AUTO,

    /** `tiny.en`. */
    @ExperimentalKggmlApi
    TINY_EN,

    /** `tiny`. */
    @ExperimentalKggmlApi
    TINY,

    /** `base.en`. */
    @ExperimentalKggmlApi
    BASE_EN,

    /** `base`. */
    @ExperimentalKggmlApi
    BASE,

    /** `small.en`. */
    @ExperimentalKggmlApi
    SMALL_EN,

    /** `small`. */
    @ExperimentalKggmlApi
    SMALL,

    /** `medium.en`. */
    @ExperimentalKggmlApi
    MEDIUM_EN,

    /** `medium`. */
    @ExperimentalKggmlApi
    MEDIUM,

    /** `large-v1`. */
    @ExperimentalKggmlApi
    LARGE_V1,

    /** `large-v2`. */
    @ExperimentalKggmlApi
    LARGE_V2,

    /** `large-v3`. */
    @ExperimentalKggmlApi
    LARGE_V3,

    /** `large-v3-turbo`. */
    @ExperimentalKggmlApi
    LARGE_V3_TURBO,
}

/**
 * Options of [WhisperEngine.transcribeStream].
 *
 * The stream is segmented into speech turns by a [VadConfig] gate (energy by default, or Silero with
 * [VadConfig.detector]): only audio the detector classifies as speech starts a turn, and audio outside a turn never
 * reaches the model. A turn is decoded with the audio around its speech too: the pre-roll before it
 * ([VadConfig.preRollMs]), the unvoiced frames inside it and its trailing silence, and zeros up to 1 s for a shorter one;
 * turns end after [VadConfig.trailingSilenceMs] of silence or are split at [VadConfig.maxTurnMs] <= 30 s, Whisper's
 * encoder window). Each finished turn is decoded once into locked
 * [com.donfuldauer.kggml.core.TranscriptionEvent.CommittedSegment]s; while a turn is still in progress, its audio so
 * far is re-decoded every [partialStepMs] of new audio into an unstable
 * [com.donfuldauer.kggml.core.TranscriptionEvent.PartialHypothesis].
 *
 * @property transcription decoding options for every decode of the stream. [TranscriptionOptions.noContext] is
 *   ignored: a stream always decodes with `no_context` and supplies its history explicitly as prompt tokens (see
 *   [carryPromptTokens]). [TranscriptionOptions.initialPrompt] conditions decodes until the first committed text
 *   exists; from then on the carried-over tokens replace it (upstream whisper.cpp semantics). With
 *   [TranscriptionOptions.language] `"auto"` (or `null` on a multilingual model) every finished turn detects its own
 *   language; partial hypotheses reuse the language of the last finished turn (and detect their own until there is
 *   one). [TranscriptionOptions.vad] must be `null` here ([WhisperEngine.transcribeStream] throws
 *   [IllegalArgumentException] otherwise): a stream detects speech with [VadConfig.detector].
 * @property vad voice-activity gate and turn segmentation.
 * @property partialStepMs audio (in ms of new turn audio) between two partial decodes of the turn in progress;
 *   `0` disables partial hypotheses. Partial decodes are conflated: if the engine is still busy when the next step
 *   is due, the backlog is skipped and only the newest audio is decoded. The default of 300 ms keeps partial
 *   latency below ~400 ms on hardware that decodes a turn within ~100 ms.
 * @property carryPromptTokens condition each decode on the text tokens of the previously committed segments
 *   (`whisper_full_params.prompt_tokens`), across pauses and across 30 s turn splits.
 * @property maxPromptTokens upper bound of carried-over tokens (the newest are kept); further capped by the model's
 *   own budget (`n_text_ctx / 2 - 1`, 223 for released Whisper models).
 * @property bufferMs capacity of the ring buffer between the audio producer and the decoder, in ms of 16 kHz audio.
 *   When it is full, collection of the audio flow is suspended (back-pressure) until the decoder catches up, so
 *   audio is never dropped and timestamps stay exact.
 */
public data class StreamingOptions(
    val transcription: TranscriptionOptions = TranscriptionOptions.DEFAULT,
    val vad: VadConfig = VadConfig(),
    val partialStepMs: Int = 300,
    val carryPromptTokens: Boolean = true,
    val maxPromptTokens: Int = DEFAULT_MAX_PROMPT_TOKENS,
    val bufferMs: Int = 30_000,
) {
    init {
        require(partialStepMs == 0 || partialStepMs in MIN_PARTIAL_STEP_MS..30_000) {
            "partialStepMs must be 0 or in $MIN_PARTIAL_STEP_MS..30000, was $partialStepMs"
        }
        require(maxPromptTokens >= 0) { "maxPromptTokens must be >= 0, was $maxPromptTokens" }
        require(bufferMs in WindowFloor.MIN_WINDOW_MS..MAX_BUFFER_MS) {
            "bufferMs must be in ${WindowFloor.MIN_WINDOW_MS}..$MAX_BUFFER_MS, was $bufferMs"
        }
    }

    /** Constants and factory functions of [StreamingOptions]. */
    public companion object {
        /** Defaults: 300 ms partial step, prompt carry-over on, 30 s buffer, default [VadConfig]. */
        public val DEFAULT: StreamingOptions = StreamingOptions()

        /** `n_text_ctx / 2` of every released Whisper model (448 / 2). */
        public const val DEFAULT_MAX_PROMPT_TOKENS: Int = 224

        /** Smallest non-zero [partialStepMs]. */
        public const val MIN_PARTIAL_STEP_MS: Int = 100

        /** Largest [bufferMs] (5 minutes of 16 kHz audio, ~19 MB). */
        public const val MAX_BUFFER_MS: Int = 300_000
    }
}

/**
 * One decoded segment.
 *
 * @property index zero-based segment index within its [TranscriptionResult].
 * @property text segment text (UTF-8 decoded; invalid byte sequences become U+FFFD).
 * @property startMs segment start, in milliseconds from the start of the transcribed buffer.
 * @property endMs segment end (`>= startMs`). Segments of [WhisperEngine.transcribe] lie within
 *   `0..`[TranscriptionResult.audioDurationMs].
 * @property noSpeechProbability whisper's no-speech probability for the segment.
 * @property words the segment's words with their times (within [startMs]..[endMs]) when the call asked for them
 *   ([TranscriptionOptions.timestamps]), otherwise empty. Experimental: word timing and its data model may change
 *   (#303). Reading it requires `@OptIn(ExperimentalKggmlApi::class)`; passing it to the constructor or to `copy` uses
 *   experimental API too.
 * @property tokens the segment's text tokens when the call asked for them ([TimestampOptions.tokens]), otherwise
 *   empty. Experimental, like [words].
 */
public data class WhisperSegment(
    val index: Int,
    val text: String,
    val startMs: Long,
    val endMs: Long,
    val noSpeechProbability: Float,
    @IntroducedAt("0.4.0") @property:ExperimentalKggmlApi val words: List<TranscriptionWord> = emptyList(),
    @IntroducedAt("0.4.0") @property:ExperimentalKggmlApi val tokens: List<WhisperToken> = emptyList(),
) {
    /** This segment as a committed [TranscriptionEvent] (with its [words]). */
    public fun toEvent(): TranscriptionEvent.CommittedSegment =
        TranscriptionEvent.CommittedSegment(index = index, text = text, startMs = startMs, endMs = endMs, words = words)
}

/**
 * Result of one [WhisperEngine.transcribe] call.
 *
 * @property segments decoded segments, in order.
 * @property audioDurationMs duration of the input audio (before the >= 1000 ms zero-padding floor).
 * @property backend the backend the transcription ran on.
 * @property language code of the language the transcription decoded with (e.g. `"de"`): the one requested, the one
 *   detected for `"auto"` / `null` on a multilingual model, or `"en"` on an English-only model. `null` only for results
 *   built by hand. Experimental (#301): reading it requires `@OptIn(ExperimentalKggmlApi::class)`; passing it to the
 *   constructor or `copy` uses experimental API.
 * @property languageProbability the detection probability of [language] when it was auto-detected, otherwise `null`
 *   (requested, or implied by an English-only model). Experimental (#301), like [language].
 * @property speechRegions with [TranscriptionOptions.vad], the speech regions that were decoded (ms of the input; empty
 *   when the input held no speech, and then [segments] is empty too); `null` without VAD. Experimental: VAD options and
 *   results may change (#302). Reading it requires `@OptIn(ExperimentalKggmlApi::class)`; passing it to the
 *   constructor or `copy` uses experimental API.
 * @property timings how long the transcription took: encoder and decoder time, the call's engine time and the
 *   real-time factor (#413); `null` for results built by hand, and for an engine result whose native timing read
 *   failed (the transcription itself is kept). Not part of [equals]. Experimental, like [speechRegions].
 */
public data class TranscriptionResult(
    val segments: List<WhisperSegment>,
    val audioDurationMs: Long,
    val backend: ComputeBackend,
    @IntroducedAt("0.4.0") @property:ExperimentalKggmlApi val language: String? = null,
    @IntroducedAt("0.4.0") @property:ExperimentalKggmlApi val languageProbability: Float? = null,
    @IntroducedAt("0.5.0") @property:ExperimentalKggmlApi val speechRegions: List<SpeechRegion>? = null,
    @IntroducedAt("0.6.0") @property:ExperimentalKggmlApi val timings: InferenceTimings? = null,
) {
    /** All segment texts concatenated and trimmed. */
    public val text: String
        get() = segments.joinToString(separator = "") { it.text }.trim()

    /**
     * Results are equal when every property but [timings] is equal, as a data class compares them ([languageProbability]
     * by `Float.equals`: `NaN` equals `NaN`, `0.0f` differs from `-0.0f`): [timings] are not compared, so two runs of the
     * same deterministic transcription give equal results.
     */
    override fun equals(other: Any?): Boolean = other is TranscriptionResult && other.compared() == compared()

    /** Hash of every property but [timings], consistent with [equals]. */
    override fun hashCode(): Int = compared().hashCode()

    // Boxed in a list, so the Float is compared by equals(), consistent with hashCode(), not by IEEE 754 `==`.
    private fun compared(): List<Any?> = listOf(segments, audioDurationMs, backend, language, languageProbability, speechRegions)

    /** The result as transcription events: every segment as committed, followed by [TranscriptionEvent.Completed]. */
    public fun toEvents(): List<TranscriptionEvent> =
        segments.map { it.toEvent() } + TranscriptionEvent.Completed(segments.size, audioDurationMs, timings)
}
