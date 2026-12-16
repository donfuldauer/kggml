package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig

// The native parameter structs of WhisperEngine's calls, built from its options.

/** `cpuThreads` as native thread count: `0` = the runtime's performance thread count. */
internal fun threadsOf(config: BackendConfig): Int =
    if (config.cpuThreads == BackendConfig.AUTO_THREADS) 0 else config.cpuThreads

/** Regions as [SpeechRegion]s, clamped to the input's [durationMs] (detection pads its last window). */
internal fun RawRegionsResult.toSpeechRegions(durationMs: Long): List<SpeechRegion> = List(size) { i ->
    val start = startEndMs[2 * i].coerceIn(0L, durationMs)
    SpeechRegion(start, startEndMs[2 * i + 1].coerceIn(start, durationMs))
}

internal fun SileroVadOptions.toRaw() = RawVadParams(
    threshold = threshold,
    minSpeechMs = minSpeechMs,
    minSilenceMs = minSilenceMs,
    maxSpeechSeconds = maxSpeechSeconds,
    speechPadMs = speechPadMs,
    overlapMs = overlapMs,
)

/**
 * `kggml_whisper_transcribe_params` of a decode of [samples] 16 kHz samples on a model of [modelFrames], with
 * the VAD [vadHandle] when [TranscriptionOptions.vad] is set.
 */
internal fun TranscriptionOptions.toRaw(
    config: BackendConfig,
    samples: Int,
    modelFrames: Int,
    vadHandle: Long = 0L,
) = RawTranscribeParams(
    language = language,
    initialPrompt = initialPrompt,
    threads = threadsOf(config),
    translate = translate,
    noContext = noContext,
    singleSegment = singleSegment,
    noTimestamps = noTimestamps,
    maxTokens = maxTokens,
    temperature = temperature,
    temperatureIncrement = temperatureIncrement,
    decoding = when (decoding) {
        is WhisperDecoding.Greedy -> RawDecoding.GREEDY
        is WhisperDecoding.BeamSearch -> RawDecoding.BEAM_SEARCH
    },
    bestOf = when (val d = decoding) {
        is WhisperDecoding.Greedy -> d.bestOf
        is WhisperDecoding.BeamSearch -> d.bestOf
    },
    beamSize = (decoding as? WhisperDecoding.BeamSearch)?.beamSize ?: WhisperDecoding.DEFAULT_BEAM_SIZE,
    noSpeechThreshold = noSpeechThreshold,
    entropyThreshold = entropyThreshold,
    logProbThreshold = logProbThreshold,
    suppressBlank = suppressBlank,
    suppressNonSpeechTokens = suppressNonSpeechTokens,
    tokenTimestamps = timestamps != null,
    timestampTokenThreshold = timestamps?.timestampTokenThreshold ?: DEFAULT_TIMESTAMP_THRESHOLD,
    timestampTokenSumThreshold = timestamps?.timestampTokenSumThreshold ?: DEFAULT_TIMESTAMP_THRESHOLD,
    maxSegmentChars = timestamps?.maxSegmentChars ?: 0,
    splitOnWord = timestamps?.splitOnWord ?: true,
    audioContext = encoderWindow.audioContextFor(samples, modelFrames),
    vadHandle = vadHandle,
    vad = vad?.toRaw() ?: RawVadParams(),
)

/** Encoder frames of every released Whisper model (30 s), until a model reports its own. */
internal const val FULL_WINDOW_FRAMES = 1_500

/** `kggml_whisper_transcribe_default_params()`'s `thold_pt` / `thold_ptsum`. */
private const val DEFAULT_TIMESTAMP_THRESHOLD = 0.01f
