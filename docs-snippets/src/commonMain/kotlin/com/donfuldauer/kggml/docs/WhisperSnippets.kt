package com.donfuldauer.kggml.docs

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.TranscriptionEvent
import com.donfuldauer.kggml.whisper.SileroVadOptions
import com.donfuldauer.kggml.whisper.StreamingOptions
import com.donfuldauer.kggml.whisper.TimestampOptions
import com.donfuldauer.kggml.whisper.TranscriptionOptions
import com.donfuldauer.kggml.whisper.WhisperBackgroundFallback
import com.donfuldauer.kggml.whisper.WhisperDecoding
import com.donfuldauer.kggml.whisper.WhisperEncoderWindow
import com.donfuldauer.kggml.whisper.WhisperEngine
import com.donfuldauer.kggml.whisper.WhisperEngineOptions
import com.donfuldauer.kggml.whisper.streaming.VadConfig
import com.donfuldauer.kggml.whisper.streaming.VadDetector
import com.donfuldauer.kggml.whisper.transcribe
import com.donfuldauer.kggml.whisper.transcribeEvents
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.Flow

// README.md snippets for :kggml-whisper. Compiled by :docs-snippets; see build.gradle.kts.

internal suspend fun whisperOneShot(modelPath: String, pcm: FloatArray) {
    // snippet:start whisper-transcribe
    // `pcm`: mono float samples in [-1, 1]. Any rate / channel count works; 16 kHz mono is passed zero-copy.
    WhisperEngine(modelPath, BackendConfig.DEFAULT).use { engine ->
        val result = engine.transcribe(pcm, sampleRate = 16_000, options = TranscriptionOptions(language = "en"))
        println("${result.text} (${result.audioDurationMs} ms on ${result.backend})")
        result.segments.forEach { println("[${it.startMs}–${it.endMs} ms] ${it.text}") }
    }
    // snippet:end whisper-transcribe
}

internal object WhisperBeamSearchSnippet {
    // snippet:start whisper-beam-search
    // Decoding options are experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun transcribeHardAudio(engine: WhisperEngine, pcm: FloatArray): String {
        // 5 beams at temperature 0: slower than greedy, often fewer errors on accents, noise and rare words.
        val options = TranscriptionOptions(language = "en", decoding = WhisperDecoding.BeamSearch(beamSize = 5))
        return engine.transcribe(pcm, options = options).text
    }
    // snippet:end whisper-beam-search
}

internal object WhisperEncoderWindowSnippet {
    // snippet:start whisper-encoder-window
    // The encoder window is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    fun liveDictation(engine: WhisperEngine, microphone: Flow<ShortArray>): Flow<TranscriptionEvent> {
        // Each speech turn and each partial hypothesis encodes only its own audio (+ 2 s margin), not 30 s.
        val transcription = TranscriptionOptions(language = "en", encoderWindow = WhisperEncoderWindow.FitAudio())
        val options = StreamingOptions(transcription = transcription)
        return engine.transcribeStream(microphone, sampleRate = 48_000, channels = 1, options = options)
    }
    // snippet:end whisper-encoder-window
}

internal object WhisperWordTimestampsSnippet {
    // snippet:start whisper-word-timestamps
    // Word timestamps are experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun printWords(engine: WhisperEngine, pcm: FloatArray) {
        val result = engine.transcribe(pcm, options = TranscriptionOptions(timestamps = TimestampOptions()))
        for (segment in result.segments) {
            for (word in segment.words) {
                println("[${word.startMs}–${word.endMs} ms] ${word.text} (p = ${word.probability})")
            }
        }
    }
    // snippet:end whisper-word-timestamps
}

/**
 * Not a README snippet: code written against the v0.3.0 API that must keep compiling without any opt-in and without
 * warnings now that `CommittedSegment` and `TranscriptionOptions` hold experimental word timestamps (#303). This
 * module compiles with `-Xwarning-level=OPT_IN_USAGE:error`.
 */
internal fun preTimestampsCallSites(): List<Any> {
    val segment = TranscriptionEvent.CommittedSegment(0, "hello", 0, 1_000)
    val edited = segment.copy(text = "hello!")
    val (index, text, startMs, endMs) = edited
    val options = TranscriptionOptions(
        language = "en",
        translate = false,
        initialPrompt = null,
        noContext = true,
        singleSegment = false,
        noTimestamps = false,
        maxTokens = 0,
        temperature = 0f,
        temperatureIncrement = 0.2f,
    )
    return listOf(index, text, startMs, endMs, options.copy(language = "de"), WhisperEngineOptions(gpuDevice = 0))
}

internal suspend fun whisperStreaming(engine: WhisperEngine, microphone: Flow<ShortArray>) {
    // snippet:start whisper-stream
    // `microphone`: 16-bit PCM chunks straight from the platform recorder (AudioRecord, AVAudioEngine, javax.sound).
    engine.transcribeStream(microphone, sampleRate = 48_000, channels = 1, options = StreamingOptions.DEFAULT)
        .collect { event ->
            when (event) {
                is TranscriptionEvent.PartialHypothesis -> showDraft(event.text) // may still change
                is TranscriptionEvent.CommittedSegment -> appendLine(event.text) // final
                is TranscriptionEvent.Completed -> println("${event.segmentCount} segments")
                is TranscriptionEvent.Error -> throw event.exception
                else -> Unit // TranscriptionEvent.Progress: offline transcriptions only
            }
        }
    // snippet:end whisper-stream
}

internal suspend fun whisperTranscribeEvents(whisper: WhisperEngine, pcm: FloatArray) {
    // snippet:start whisper-transcribe-events
    // Progress reporting is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun transcribeLongFile(engine: WhisperEngine, podcast: FloatArray) {
        engine.transcribeEvents(podcast).collect { event ->
            when (event) {
                is TranscriptionEvent.Progress -> showProgress(event.percent) // 0..100, once per 30 s window
                is TranscriptionEvent.CommittedSegment -> appendLine(event.text) // final, as soon as it is decoded
                is TranscriptionEvent.Completed -> println("${event.segmentCount} segments")
                is TranscriptionEvent.Error -> throw event.exception
                is TranscriptionEvent.PartialHypothesis -> Unit // live streams only
            }
        }
        // Or keep the whole result (language, speech regions) and get the same events on the way:
        val result = engine.transcribe(podcast) { event ->
            if (event is TranscriptionEvent.Progress) showProgress(event.percent)
        }
        println("[${result.language}] ${result.text}")
    }
    // snippet:end whisper-transcribe-events
    transcribeLongFile(whisper, pcm)
}

internal suspend fun whisperDetectLanguage(modelPath: String, pcm: FloatArray) {
    // snippet:start whisper-detect-language
    // Language detection is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun transcribeInItsLanguage(audio: FloatArray) {
        // A multilingual model, e.g. ggml-base.bin (not .en).
        WhisperEngine(modelPath).use { engine ->
            val detected = engine.detectLanguage(audio) // first 30 s: one encoder pass and one decoder step
            detected.probabilities.take(3).forEach { println("${it.name}: ${it.probability}") }
            val result = engine.transcribe(audio, options = TranscriptionOptions(language = detected.language))
            println("[${result.language}] ${result.text}")
        }
    }
    // snippet:end whisper-detect-language
    transcribeInItsLanguage(pcm)
}

internal suspend fun whisperSileroVad(modelPath: String, pcm: FloatArray, mic: Flow<ShortArray>) {
    // snippet:start whisper-silero-vad
    // Silero voice activity detection is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun transcribeSpeechOnly(audio: FloatArray, microphone: Flow<ShortArray>) {
        // ggml-silero-v6.2.0.bin: whisper.cpp's models/download-vad-model.sh, or huggingface.co/ggml-org/whisper-vad
        val options = WhisperEngineOptions(vadModelPath = "/models/ggml-silero-v6.2.0.bin")
        WhisperEngine(modelPath, options = options).use { engine ->
            // Offline: only the detected speech is decoded; every time still refers to the whole recording.
            val result = engine.transcribe(audio, options = TranscriptionOptions(vad = SileroVadOptions()))
            result.speechRegions?.forEach { println("speech ${it.startMs}–${it.endMs} ms") }
            println(result.text)
            // Live: Silero instead of the energy gate segments the speech turns, robust in background noise.
            val streaming = StreamingOptions(vad = VadConfig(detector = VadDetector.Silero()))
            engine.transcribeStream(microphone, sampleRate = 48_000, options = streaming).collect { println(it) }
        }
    }
    // snippet:end whisper-silero-vad
    transcribeSpeechOnly(pcm, mic)
}

internal suspend fun whisperBackground(modelPath: String, appScope: CoroutineScope) {
    // snippet:start whisper-ios-background
    // Background-safe from the start: whisper.cpp is loaded with use_gpu = false (Accelerate / NEON only).
    val backgroundEngine = WhisperEngine(modelPath, BackendConfig.CPU)
    check(!backgroundEngine.usesGpu)

    // Or use Metal / Core ML in the foreground and drop to the CPU while the app is in the background.
    val engine = WhisperEngine(modelPath, BackendConfig(backend = ComputeBackend.NPU_COREML))
    val fallback = WhisperBackgroundFallback(engine, appScope)
    // Call these from your lifecycle callbacks. On iOS, `engine.observeAppLifecycle(appScope)` wires them to the
    // UIApplication notifications for you; call it on the main thread, before the first transcription.
    fallback.onEnterBackground() // aborts in-flight GPU work, reloads with ComputeBackend.CPU_ONLY
    fallback.onEnterForeground() // restores the previous BackendConfig
    // snippet:end whisper-ios-background
    fallback.close()
    engine.close()
    backgroundEngine.close()
}

private fun showDraft(text: String) = println("… $text")

private fun appendLine(text: String) = println(text)

private fun showProgress(percent: Int) = println("$percent %")
