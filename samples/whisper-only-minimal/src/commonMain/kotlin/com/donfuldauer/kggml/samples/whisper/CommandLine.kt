package com.donfuldauer.kggml.samples.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.whisper.TranscriptionResult
import com.donfuldauer.kggml.whisper.WhisperSegment
import kotlin.coroutines.cancellation.CancellationException
import kotlin.time.Duration
import kotlin.time.TimeSource

/** The command-line usage of the sample's macOS executable. */
const val COMMAND_LINE_USAGE: String =
    "usage: whisper-only-minimal <model.bin> <audio.wav|audio.pcm> [--backend CPU_ONLY|GPU|AUTO]"

// The exit statuses carry a CLI_ prefix: the iOS framework exports commonMain's constants to its Objective-C header,
// where EXIT_SUCCESS / EXIT_FAILURE would collide with the <stdlib.h> macros.

/** Exit status of a successful [runCommandLine]. */
const val CLI_EXIT_OK: Int = 0

/** Exit status of [runCommandLine] when the model, the audio or the transcription failed. */
const val CLI_EXIT_FAILURE: Int = 1

/** Exit status of [runCommandLine] for a malformed command line. */
const val CLI_EXIT_USAGE: Int = 2

/** A parsed command line: transcribe [audioPath] with the model at [modelPath] on [backend]. */
data class CommandLineRequest(val modelPath: String, val audioPath: String, val backend: BackendChoice = BackendChoice.CPU_ONLY)

/** Thrown by [parseCommandLine] for a malformed command line; [message] says what is wrong. */
class CommandLineUsageException(message: String) : IllegalArgumentException(message)

/**
 * Parses `<model> <audio> [--backend CPU_ONLY|GPU|AUTO]` (the option may also come first; `--backend=X` works too). The
 * backend defaults to `CPU_ONLY`, as in the apps.
 *
 * @throws CommandLineUsageException for a missing or extra argument, an unknown option or an unknown backend.
 */
fun parseCommandLine(args: List<String>): CommandLineRequest {
    val positional = mutableListOf<String>()
    var backend = BackendChoice.CPU_ONLY
    var i = 0
    while (i < args.size) {
        val arg = args[i]
        when {
            arg == "--backend" -> {
                val value = args.getOrNull(i + 1) ?: usageError("--backend needs a value")
                backend = parseBackendChoice(value)
                i++
            }
            arg.startsWith("--backend=") -> backend = parseBackendChoice(arg.substringAfter('='))
            arg.startsWith("--") -> usageError("unknown option $arg")
            else -> positional += arg
        }
        i++
    }
    if (positional.size != 2) usageError("expected a model and an audio file, got ${positional.size} argument(s)")
    if (positional.any { it.isBlank() }) usageError("the model and audio paths must not be empty")
    return CommandLineRequest(positional[0], positional[1], backend)
}

private fun parseBackendChoice(value: String): BackendChoice =
    BackendChoice.entries.firstOrNull { it.name.equals(value, ignoreCase = true) }
        ?: usageError("unknown backend $value (CPU_ONLY, GPU or AUTO)")

private fun usageError(message: String): Nothing = throw CommandLineUsageException(message)

/**
 * The command-line sample: parses [args] ([parseCommandLine]), reads and decodes the audio file ([parsePcmFile]),
 * transcribes it with a whisper engine from [factory] and prints the audio, the backend it ran on (with the fallback
 * reason, when it is not the requested one) and every segment with its time range to [out]. Errors go to [err].
 *
 * @param readFile reads a whole file, throwing [IllegalStateException] (reported as an unreadable file) when it cannot.
 * @return [CLI_EXIT_OK], [CLI_EXIT_USAGE] for a malformed command line, or [CLI_EXIT_FAILURE].
 */
suspend fun runCommandLine(
    args: List<String>,
    readFile: (String) -> ByteArray,
    out: (String) -> Unit,
    err: (String) -> Unit,
    factory: SpeechEngineFactory = WhisperSpeechEngine.Factory,
    timeSource: TimeSource = TimeSource.Monotonic,
): Int {
    val request = try {
        parseCommandLine(args)
    } catch (e: CommandLineUsageException) {
        err("error: ${e.message}")
        err(COMMAND_LINE_USAGE)
        return CLI_EXIT_USAGE
    }
    return try {
        val audio = parsePcmFile(readAudio(request.audioPath, readFile))
        out("Audio: ${request.audioPath} (${audio.sampleRate} Hz, ${audio.channels} channel(s), ${audio.durationMs} ms)")
        out("Model: ${request.modelPath}")
        val requested = request.backend.toComputeBackend()
        factory.open(request.modelPath, BackendConfig(backend = requested)).use { engine ->
            val mark = timeSource.markNow()
            val result = engine.transcribe(audio)
            formatCommandLineResult(result, requested, engine.backendFallbackReason, mark.elapsedNow()).forEach(out)
        }
        CLI_EXIT_OK
    } catch (e: CancellationException) {
        throw e
    } catch (e: UnreadableFileException) {
        err("error: ${e.message}")
        CLI_EXIT_FAILURE
    } catch (e: UnsupportedAudioException) {
        err("error: ${request.audioPath}: ${e.message}")
        CLI_EXIT_FAILURE
    } catch (e: InferenceException) {
        err("error: ${e::class.simpleName}: ${e.message}")
        CLI_EXIT_FAILURE
    }
}

/** The result lines [runCommandLine] prints after a transcription. */
fun formatCommandLineResult(
    result: TranscriptionResult,
    requested: ComputeBackend,
    fallbackReason: String?,
    elapsed: Duration,
): List<String> =
    buildList {
        val usesGpu = result.backend != ComputeBackend.CPU_ONLY
        add("Requested $requested, ran on ${result.backend} (use_gpu=$usesGpu)")
        if (fallbackReason != null) add("Fallback: $fallbackReason")
        add("${result.segments.size} segment(s) in ${elapsed.inWholeMilliseconds} ms")
        result.segments.forEach { add(formatSegment(it)) }
    }

/** `[mm:ss.SSS --> mm:ss.SSS] text`, the segment's time range in the transcribed audio and its trimmed text. */
fun formatSegment(segment: WhisperSegment): String =
    "[${formatTimestamp(segment.startMs)} --> ${formatTimestamp(segment.endMs)}] ${segment.text.trim()}"

/** [ms] as `mm:ss.SSS` (minutes keep counting past 59). */
fun formatTimestamp(ms: Long): String {
    val clamped = ms.coerceAtLeast(0)
    val minutes = clamped / MS_PER_MINUTE
    val seconds = clamped % MS_PER_MINUTE / MS_PER_SECOND
    val millis = clamped % MS_PER_SECOND
    return "${minutes.pad(2)}:${seconds.pad(2)}.${millis.pad(MILLIS_DIGITS)}"
}

private fun Long.pad(width: Int): String = toString().padStart(width, '0')

private const val MS_PER_SECOND = 1_000L
private const val MS_PER_MINUTE = 60_000L
private const val MILLIS_DIGITS = 3

private class UnreadableFileException(message: String) : Exception(message)

private fun readAudio(path: String, readFile: (String) -> ByteArray): ByteArray = try {
    readFile(path)
} catch (e: CancellationException) {
    throw e // an IllegalStateException on the JVM: never reported as an unreadable file
} catch (e: IllegalStateException) {
    throw UnreadableFileException("cannot read $path: ${e.message ?: e::class.simpleName}")
}
