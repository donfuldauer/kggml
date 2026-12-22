package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.InferenceCancelledException
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import kotlin.random.Random
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * [NativeTranscribeContract] on the JVM through the JNI bridge (`kggml_transcribe_jni` -> `kggml_transcribe` -> shared
 * ggml), plus JVM-only checks: the Kotlin fixture writer matches the C++ one byte for byte, a native abort reaches a
 * running transcription through the JNI test hooks, and the JNI argument checks.
 *
 * Skipped unless Gradle found the host builds (`build/native/lib` + `build/native-transcribe/lib`); with
 * `-Pkggml.requireNative=true` a missing library is a failure instead.
 */
class JvmNativeTranscribeTest : NativeTranscribeContract() {
    private val requireNative = System.getProperty("kggml.test.requireNative").toBoolean()
    private val tempDir: File = Files.createTempDirectory("kggml-transcribe-test").toFile().apply { deleteOnExit() }

    override fun writeTempFile(prefix: String, suffix: String, bytes: ByteArray): String =
        File.createTempFile(prefix, suffix, tempDir).apply {
            deleteOnExit()
            writeBytes(bytes)
        }.absolutePath

    override fun deleteFile(path: String) {
        File(path).delete()
    }

    @BeforeTest
    fun requireNativeLibrary() {
        val present = System.getProperty("kggml.transcribe.native.path") != null
        if (requireNative) assertTrue(present, "-Pkggml.requireNative=true but the transcribe host build was not found")
        assumeTrue(present, "native transcribe host build not found; run kggml-transcribe/native/scripts/build-host.sh")
        // The JNI-only tests call KggmlTranscribeJni directly: load the libraries as the bridge would, so each test
        // also runs alone in a fresh JVM.
        jvmTranscribeLoader.load()
    }

    private fun requireHooks() {
        val available = KggmlTranscribeJni.nativeTestHooksAvailable()
        if (requireNative) {
            assertTrue(available, "-Pkggml.requireNative=true but the host build has no KGGML_TRANSCRIBE_TEST_HOOKS")
        }
        assumeTrue(available, "host build without KGGML_TRANSCRIBE_TEST_HOOKS")
    }

    @Test
    fun theKotlinFixtureMatchesTheNativeWriter() {
        // SHA-256 of write_tiny_moonshine() in kggml-transcribe/native/tests/fixtures.cpp (ggml's gguf_* API).
        val digest = MessageDigest.getInstance("SHA-256").digest(TinyMoonshineModel.bytes())
        assertEquals(
            "67b68af0890ecab8f2529f7a2660f1b896523c615329b7eeb3cd82c7035946f1",
            digest.joinToString("") { "%02x".format(it) },
        )
    }

    @Test
    fun aRecordingLongerThanOneSliceConvertsLikeAStreamOfSmallChunks() {
        // The JNI bridge converts in slices of 65,536 samples; the result must not depend on where they are cut.
        val bridge = JniTranscribeBridge(jvmTranscribeLoader::load)
        val frames = 100_001
        val input = Random(206).let { random -> FloatArray(frames * 2) { random.nextFloat() * 2f - 1f } }
        val expected = ArrayList<Float>()
        val buffer = FloatArray(4_096)
        val resampler = bridge.resamplerCreate(48_000, 2).handle
        for (start in 0 until frames step 1_000) {
            val n = minOf(1_000, frames - start)
            val result = bridge.resamplerProcess(resampler, input.copyOfRange(start * 2, (start + n) * 2), n, 2, buffer)
            assertEquals(TranscribeStatus.OK, result.status)
            repeat(result.value) { expected += buffer[it] }
        }
        repeat(bridge.resamplerFlush(resampler, buffer).value) { expected += buffer[it] }
        bridge.resamplerFree(resampler)

        val out = FloatArray(expected.size)
        assertEquals(RawIntResult(TranscribeStatus.OK, out.size), bridge.pcmConvert(input, frames, 2, 48_000, out))
        assertContentEquals(expected.toFloatArray(), out)
        val short = FloatArray(out.size - 1)
        assertEquals(TranscribeStatus.BUFFER_TOO_SMALL, bridge.pcmConvert(input, frames, 2, 48_000, short).status)
        assertTrue(short.all { it == 0f }, "nothing is written")
    }

    @Test
    fun aNativeAbortCancelsARunningTranscriptionThroughJni() {
        requireHooks()
        val path = writeTempFile("kggml-tiny-moonshine-", ".gguf", TinyMoonshineModel.bytes())
        val before = KggmlTranscribeJni.nativeTestLiveContexts()
        runBlocking {
            val bridge = JniTranscribeBridge(jvmTranscribeLoader::load)
            // Every context latches its abort at its first poll: the run is cancelled from inside native code.
            val aborting = object : NativeTranscribeBridge by bridge {
                override fun init(params: RawContextParams): RawHandleResult {
                    val created = bridge.init(params)
                    if (created.status == TranscribeStatus.OK) KggmlTranscribeJni.nativeTestAbortAfterPolls(created.handle, 0)
                    return created
                }
            }
            val engine = TranscribeEngine.open(
                path,
                BackendConfig.CPU,
                TranscribeEngineOptions(),
                TranscribeBridgeHolder { aborting },
                { platformAvailableBackends() },
                com.donfuldauer.kggml.core.SerialDispatcherFactory.Default,
            )
            val e = assertFailsWith<InferenceCancelledException> { engine.transcribe(FloatArray(32_000) { 0.1f }) }
            assertTrue(e.message.orEmpty().contains("CANCELLED"), e.message)
            engine.closeAndAwait()
        }
        assertEquals(before, KggmlTranscribeJni.nativeTestLiveContexts(), "the context was freed")
        deleteFile(path)
    }

    @Test
    fun jniArgumentChecksReturnInvalidArgument() {
        val invalid = TranscribeStatus.INVALID_ARGUMENT
        assertEquals(invalid, KggmlTranscribeJni.nativeInit("/x".encodeToByteArray(), IntArray(2), LongArray(1)))
        assertEquals(invalid, KggmlTranscribeJni.nativeInit("/x\u0000y".encodeToByteArray(), IntArray(3), LongArray(1)))
        assertEquals(-1L, KggmlTranscribeJni.nativePcmResampledLength(-1, 48_000))
        assertEquals(16_000L, KggmlTranscribeJni.nativePcmResampledLength(48_000, 48_000))
        assertEquals(invalid, KggmlTranscribeJni.nativeStreamFeed(0, FloatArray(4), 2, 4, IntArray(1)))
    }

    @Test
    fun theJniBridgeReturnsNoValuesForAFailedCall() {
        val bridge = JniTranscribeBridge(jvmTranscribeLoader::load)
        val invalid = TranscribeStatus.INVALID_ARGUMENT
        val noContext = 0L
        assertEquals(RawHandleResult(invalid, 0L), bridge.init(RawContextParams("", TranscribeBackendKind.CPU, 1, false)))
        assertEquals(invalid, bridge.modelInfo(noContext).status)
        val language = bridge.language(noContext, 0)
        assertEquals(invalid, language.status)
        assertNull(language.text)
        assertEquals(invalid, bridge.result(noContext).status)
        assertEquals(invalid, bridge.segment(noContext, 0).status)
        assertEquals(invalid, bridge.streamText(noContext).status)
        assertEquals(RawFeedResult(invalid, false), bridge.streamFeed(noContext, FloatArray(4), 0, 4))
        assertEquals(invalid, bridge.run(noContext, FloatArray(4), 4, null))
        assertEquals(invalid, bridge.streamBegin(noContext, "en", 0, -1))
        assertEquals(RawIntResult(invalid, 0), bridge.streamChunkCount(noContext))
        assertEquals(RawIntResult(invalid, 0), bridge.streamChunkMs(noContext, 0))
        assertEquals(invalid, bridge.streamFinalize(noContext))
        assertEquals(invalid, bridge.streamReset(noContext))
        val resampler = bridge.resamplerCreate(0, 1)
        assertTrue(resampler.status != TranscribeStatus.OK && resampler.handle == 0L, "$resampler")
        val converted = bridge.pcmConvert(FloatArray(4), 4, 0, 16_000, FloatArray(4))
        assertTrue(converted.status != TranscribeStatus.OK && converted.value == 0, "$converted")
        assertTrue(bridge.statusName(invalid).isNotEmpty())
        assertTrue(bridge.lastError().isNotEmpty(), "the failed call left a diagnostic")
        assertTrue(bridge.families().contains("moonshine_streaming"), bridge.families())
    }
}
