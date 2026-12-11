package com.donfuldauer.kggml.samples.whisper

import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.whisper.TranscriptionResult
import com.donfuldauer.kggml.whisper.WhisperSegment
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.TestTimeSource
import kotlinx.coroutines.test.runTest

class CommandLineTest {
    @Test
    fun parsesModelAudioAndBackend() {
        assertEquals(CommandLineRequest("m.bin", "a.pcm", BackendChoice.CPU_ONLY), parseCommandLine(listOf("m.bin", "a.pcm")))
        assertEquals(
            CommandLineRequest("m.bin", "a.pcm", BackendChoice.GPU),
            parseCommandLine(listOf("m.bin", "a.pcm", "--backend", "GPU")),
        )
        assertEquals(
            CommandLineRequest("m.bin", "a.pcm", BackendChoice.AUTO),
            parseCommandLine(listOf("--backend=auto", "m.bin", "a.pcm")),
        )
    }

    @Test
    fun rejectsMalformedCommandLines() {
        val cases = mapOf(
            listOf<String>() to "expected a model and an audio file, got 0 argument(s)",
            listOf("m.bin") to "expected a model and an audio file, got 1 argument(s)",
            listOf("m.bin", "a.pcm", "b.wav") to "expected a model and an audio file, got 3 argument(s)",
            listOf("m.bin", "a.pcm", "--backend") to "--backend needs a value",
            listOf("m.bin", "a.pcm", "--backend", "TPU") to "unknown backend TPU (CPU_ONLY, GPU or AUTO)",
            listOf("m.bin", "a.pcm", "--verbose") to "unknown option --verbose",
            listOf("", "a.pcm") to "the model and audio paths must not be empty",
            listOf("m.bin", " ") to "the model and audio paths must not be empty",
        )
        cases.forEach { (args, message) ->
            assertEquals(message, assertFailsWith<CommandLineUsageException> { parseCommandLine(args) }.message, "$args")
        }
    }

    @Test
    fun formatsTimestampsAndSegments() {
        assertEquals("00:00.000", formatTimestamp(0))
        assertEquals("00:01.250", formatTimestamp(1_250))
        assertEquals("01:05.007", formatTimestamp(65_007))
        assertEquals("75:00.000", formatTimestamp(4_500_000))
        assertEquals("00:00.000", formatTimestamp(-5))
        assertEquals("[00:00.500 --> 00:00.900] my fellow", formatSegment(WhisperSegment(1, " my fellow ", 500, 900, 0f)))
    }

    @Test
    fun formatsTheResultWithAndWithoutAFallbackReason() {
        val result = TranscriptionResult(listOf(WhisperSegment(0, " Hi", 0, 1_000, 0f)), 1_000, ComputeBackend.CPU_ONLY)
        assertEquals(
            listOf(
                "Requested GPU_METAL, ran on CPU_ONLY (use_gpu=false)",
                "Fallback: Metal unavailable",
                "1 segment(s) in 42 ms",
                "[00:00.000 --> 00:01.000] Hi",
            ),
            formatCommandLineResult(result, ComputeBackend.GPU_METAL, "Metal unavailable", 42.milliseconds),
        )
        assertEquals(
            listOf("Requested GPU_METAL, ran on GPU_METAL (use_gpu=true)", "0 segment(s) in 0 ms"),
            formatCommandLineResult(
                result.copy(segments = emptyList(), backend = ComputeBackend.GPU_METAL),
                ComputeBackend.GPU_METAL,
                null,
                0.milliseconds,
            ),
        )
    }

    private class Run(val status: Int, val out: List<String>, val err: List<String>)

    private suspend fun runCli(
        args: List<String>,
        files: Map<String, ByteArray> = mapOf("a.pcm" to silentRawPcm(1_600)),
        factory: SpeechEngineFactory = SpeechEngineFactory { path, config -> FakeSpeechEngine(path, config) },
        time: TestTimeSource = TestTimeSource(),
    ): Run {
        val out = mutableListOf<String>()
        val err = mutableListOf<String>()
        val status = runCommandLine(
            args,
            readFile = { files[it] ?: throw IllegalStateException("no such file") },
            out = out::add,
            err = err::add,
            factory = factory,
            timeSource = time,
        )
        return Run(status, out, err)
    }

    @Test
    fun transcribesAndPrintsTheSegments() = runTest {
        val opened = mutableListOf<FakeSpeechEngine>()
        val time = TestTimeSource()
        val run = runCli(
            listOf("m.bin", "a.pcm"),
            factory = { path, config -> FakeSpeechEngine(path, config, timeSource = time).also { opened += it } },
            time = time,
        )
        assertEquals(CLI_EXIT_OK, run.status, "${run.err}")
        assertEquals(
            listOf(
                "Audio: a.pcm (16000 Hz, 1 channel(s), 100 ms)",
                "Model: m.bin",
                "Requested CPU_ONLY, ran on CPU_ONLY (use_gpu=false)",
                "2 segment(s) in 120 ms",
                "[00:00.000 --> 00:00.500] And so",
                "[00:00.500 --> 00:00.900] my fellow",
            ),
            run.out,
        )
        assertTrue(run.err.isEmpty())
        assertEquals("m.bin", opened.single().modelPath)
        assertEquals(listOf("transcribe 1600"), opened.single().log)
        assertTrue(opened.single().closed, "the engine must be closed after the run")
    }

    @Test
    fun printsTheFallbackReasonOfTheEngine() = runTest {
        val run = runCli(
            listOf("m.bin", "a.pcm", "--backend", "GPU"),
            factory = { path, config ->
                FakeSpeechEngine(path, config, unavailable = setOf(platformGpuBackend), backendFallbackReason = "no GPU here")
            },
        )
        assertEquals(CLI_EXIT_OK, run.status)
        assertEquals("Requested $platformGpuBackend, ran on CPU_ONLY (use_gpu=false)", run.out[2])
        assertEquals("Fallback: no GPU here", run.out[3])
    }

    @Test
    fun usageErrorsExitWithTwo() = runTest {
        val run = runCli(listOf("m.bin"))
        assertEquals(CLI_EXIT_USAGE, run.status)
        assertEquals(listOf("error: expected a model and an audio file, got 1 argument(s)", COMMAND_LINE_USAGE), run.err)
        assertTrue(run.out.isEmpty())
    }

    @Test
    fun unreadableAndUndecodableAudioFail() = runTest {
        val missing = runCli(listOf("m.bin", "missing.wav"))
        assertEquals(CLI_EXIT_FAILURE, missing.status)
        assertEquals(listOf("error: cannot read missing.wav: no such file"), missing.err)

        val odd = runCli(listOf("m.bin", "odd.pcm"), files = mapOf("odd.pcm" to ByteArray(3)))
        assertEquals(CLI_EXIT_FAILURE, odd.status)
        assertTrue(odd.err.single().startsWith("error: odd.pcm: Raw PCM must be 16-bit"), "${odd.err}")
    }

    @Test
    fun engineErrorsAreReportedTyped() = runTest {
        val failing = runCli(listOf("bad.bin", "a.pcm"), factory = { _, _ -> throw ModelLoadException("bad magic") })
        assertEquals(CLI_EXIT_FAILURE, failing.status)
        assertEquals(listOf("error: ModelLoadException: bad magic"), failing.err)
        assertEquals(listOf("Audio: a.pcm (16000 Hz, 1 channel(s), 100 ms)", "Model: bad.bin"), failing.out)
    }

    /** Raw 16 kHz mono s16le PCM (no RIFF header) of [samples] silent samples. */
    private fun silentRawPcm(samples: Int): ByteArray = ByteArray(samples * 2)
}
