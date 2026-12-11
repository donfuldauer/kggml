@file:OptIn(ExperimentalForeignApi::class)

package com.donfuldauer.kggml.samples.whisper

import kotlin.math.PI
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.test.fail
import kotlin.time.Duration.Companion.seconds
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.toKString
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import platform.posix.getenv

/**
 * The macOS command-line sample ([runCommandLine] with the executable's own [readFileBytes]) against the REAL whisper
 * engine linked from the klibs, with the synthetic [TinyWhisperModel] (meaningless text: the tests check the audio, the
 * backend and the segment lines, not words).
 *
 * [transcribesTheFixtureWav] reads the fixture WAV named by `KGGML_SAMPLE_FIXTURE_WAV`, set by the build to whisper.cpp's
 * `samples/jfk.wav` in this checkout (or `-Pkggml.sample.fixtureWav`). When `KGGML_SAMPLE_REQUIRE_FIXTURE` is `true`
 * (`-Pkggml.requireNative=true`, as in CI) a missing fixture fails the test instead of leaving it to the generated WAV.
 */
class MacosCommandLineTest {
    private fun nativeTest(name: String, block: suspend () -> Unit) = runTest(timeout = 180.seconds) {
        if (!nativeWhisperAvailable(name)) return@runTest
        withContext(Dispatchers.Default) { block() }
    }

    private class Captured {
        val out = mutableListOf<String>()
        val err = mutableListOf<String>()
    }

    private suspend fun runCli(vararg args: String): Pair<Int, Captured> {
        val captured = Captured()
        val status = runCommandLine(args.asList(), ::readFileBytes, captured.out::add, captured.err::add)
        return status to captured
    }

    private fun assertTranscribed(status: Int, captured: Captured, audioPath: String) {
        assertEquals(CLI_EXIT_OK, status, "stderr: ${captured.err}")
        assertTrue(captured.err.isEmpty(), "stderr: ${captured.err}")
        val audio = parsePcmFile(readFileBytes(audioPath))
        assertEquals(
            "Audio: $audioPath (${audio.sampleRate} Hz, ${audio.channels} channel(s), ${audio.durationMs} ms)",
            captured.out[0],
        )
        assertEquals("Requested CPU_ONLY, ran on CPU_ONLY (use_gpu=false)", captured.out[2], captured.out.joinToString("\n"))
        val segments = Regex("""^(\d+) segment\(s\) in \d+ ms$""").find(captured.out[3])?.groupValues?.get(1)?.toInt()
            ?: fail("no segment count line: ${captured.out}")
        val segmentLines = captured.out.drop(4)
        assertEquals(segments, segmentLines.size, captured.out.joinToString("\n"))
        val timed = Regex("""^\[\d{2}:\d{2}\.\d{3} --> \d{2}:\d{2}\.\d{3}] """)
        segmentLines.forEach { assertTrue(timed.containsMatchIn(it), "not a segment line: $it") }
    }

    @Test
    fun transcribesTheFixtureWav() = nativeTest("transcribesTheFixtureWav") {
        val wav = getenv("KGGML_SAMPLE_FIXTURE_WAV")?.toKString()?.takeIf { it.isNotEmpty() }
        if (wav == null) {
            if (getenv("KGGML_SAMPLE_REQUIRE_FIXTURE")?.toKString() == "true") {
                fail("KGGML_SAMPLE_FIXTURE_WAV is not set: initialize the whisper.cpp submodule (its samples/jfk.wav)")
            }
            println("transcribesTheFixtureWav: no fixture WAV (KGGML_SAMPLE_FIXTURE_WAV); covered by the generated WAV test")
            return@nativeTest
        }
        val model = NativeTestEnvironment.writeTempFile("ggml-tiny-synthetic.bin", TinyWhisperModel.bytes())
        val (status, captured) = runCli(model, wav, "--backend", "CPU_ONLY")
        assertTranscribed(status, captured, wav)
    }

    @Test
    fun transcribesAGeneratedWavFile() = nativeTest("transcribesAGeneratedWavFile") {
        val model = NativeTestEnvironment.writeTempFile("ggml-tiny-synthetic.bin", TinyWhisperModel.bytes())
        val wav = NativeTestEnvironment.writeTempFile("tone.wav", toneWav(seconds = 2))
        val (status, captured) = runCli("--backend=cpu_only", model, wav)
        assertTranscribed(status, captured, wav)
        assertTrue(captured.out[0].endsWith("(16000 Hz, 1 channel(s), 2000 ms)"), captured.out[0])
    }

    @Test
    fun invalidModelFailsWithATypedError() = nativeTest("invalidModelFailsWithATypedError") {
        val garbage = NativeTestEnvironment.writeTempFile("garbage.bin", "not a whisper model".encodeToByteArray())
        val wav = NativeTestEnvironment.writeTempFile("tone.wav", toneWav(seconds = 1))
        val (status, captured) = runCli(garbage, wav)
        assertEquals(CLI_EXIT_FAILURE, status)
        assertTrue(captured.err.single().startsWith("error: ModelLoadException: "), "stderr: ${captured.err}")
    }

    @Test
    fun missingAudioFileFails() = runTest {
        val (status, captured) = runCli("model.bin", "/nonexistent/kggml-minimal/missing.wav")
        assertEquals(CLI_EXIT_FAILURE, status)
        assertEquals("error: cannot read /nonexistent/kggml-minimal/missing.wav: no such file or not readable", captured.err.single())
        assertTrue(captured.out.isEmpty())
    }

    @Test
    fun readFileBytesReadsTheWholeFile() {
        val bytes = ByteArray(100_000) { it.toByte() }
        assertTrue(readFileBytes(NativeTestEnvironment.writeTempFile("bytes.bin", bytes)).contentEquals(bytes))
    }

    /** A 16 kHz mono 16-bit PCM RIFF/WAVE file of a 330 Hz tone. */
    private fun toneWav(seconds: Int): ByteArray {
        val rate = 16_000
        val samples = seconds * rate
        val data = samples * 2
        val out = ByteArray(44 + data)
        fun ascii(at: Int, s: String) = s.forEachIndexed { i, c -> out[at + i] = c.code.toByte() }
        fun le16(at: Int, v: Int) {
            out[at] = v.toByte()
            out[at + 1] = (v shr 8).toByte()
        }
        fun le32(at: Int, v: Int) {
            le16(at, v and 0xFFFF)
            le16(at + 2, v ushr 16)
        }
        ascii(0, "RIFF")
        le32(4, 36 + data)
        ascii(8, "WAVE")
        ascii(12, "fmt ")
        le32(16, 16)
        le16(20, 1)
        le16(22, 1)
        le32(24, rate)
        le32(28, rate * 2)
        le16(32, 2)
        le16(34, 16)
        ascii(36, "data")
        le32(40, data)
        for (i in 0 until samples) le16(44 + i * 2, (sin(2 * PI * 330 * i / rate) * 6_000).toInt())
        return out
    }
}
