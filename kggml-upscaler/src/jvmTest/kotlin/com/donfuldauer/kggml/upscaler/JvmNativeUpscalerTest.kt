package com.donfuldauer.kggml.upscaler

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.ConcurrentLinkedQueue
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * [NativeUpscalerContract] on the JVM through the JNI bridge (`kggml_upscaler_jni` -> `kggml_upscaler` -> shared
 * ggml), plus JVM-only checks: the Kotlin fixture writer matches the C++ one byte for byte, and a full [ImageUpscaler]
 * driven through the real JNI bridge with the native test hooks of the host build (a model-less stub upscaler and the
 * wrapper's simulated tile loop, which runs the exact native progress dispatch, latched abort, image hand-over and
 * `kggml_upscaler_image_free` path of a real upscale).
 *
 * Skipped unless Gradle found the host builds (`build/native/lib` + `build/native-upscaler/lib`); with
 * `-Pkggml.requireNative=true` a missing library is a failure instead.
 */
class JvmNativeUpscalerTest : NativeUpscalerContract() {
    private val requireNative = System.getProperty("kggml.test.requireNative").toBoolean()
    private val tempDir: File = Files.createTempDirectory("kggml-upscaler-test").toFile().apply { deleteOnExit() }

    override fun writeTempFile(prefix: String, suffix: String, bytes: ByteArray): String =
        File.createTempFile(prefix, suffix, tempDir).apply {
            deleteOnExit()
            writeBytes(bytes)
        }.absolutePath

    override fun deleteFile(path: String) {
        File(path).delete()
    }

    override fun directoryPath(): String = tempDir.absolutePath

    @BeforeTest
    fun requireNativeLibrary() {
        val present = System.getProperty("kggml.upscaler.native.path") != null
        if (requireNative) assertTrue(present, "-Pkggml.requireNative=true but the upscaler host build was not found")
        assumeTrue(present, "native upscaler host build not found; run kggml-upscaler/native/scripts/build-host.sh")
    }

    private fun requireHooks() {
        val available = KggmlUpscalerJni.nativeTestHooksAvailable()
        if (requireNative) assertTrue(available, "-Pkggml.requireNative=true but the host build has no KGGML_UPSCALER_TEST_HOOKS")
        assumeTrue(available, "host build without KGGML_UPSCALER_TEST_HOOKS")
    }

    @Test
    fun theKotlinFixtureMatchesTheNativeWriter() {
        // SHA-256 of tiny_esrgan_bytes(scale) in kggml-upscaler/native/tests/fixtures.cpp (ggml's gguf_* API).
        val expected = mapOf(
            1 to "869b43270a96cc7cf6f4204fdc70d65b752609c2a19fd26cf92f042f181e9638",
            2 to "166109ea123023d027635ea7aed7df9da1609d2432e53cba8a3053eec4602daf",
            4 to "16d5e45ef52a890dfebd186ea47e7e07115d9db8fc6ad2ea40b68708bbd2ef20",
        )
        for ((scale, sha) in expected) {
            val digest = MessageDigest.getInstance("SHA-256").digest(TinyEsrganModel.bytes(scale))
            assertEquals(sha, digest.joinToString("") { "%02x".format(it) }, "scale $scale")
        }
    }

    /**
     * The real JNI bridge, except that upscalers are model-less stubs of [scale] and upscaling runs the native
     * simulated tile loop with [tiles] tiles (both through the JNI test entry points).
     */
    private class StubJniBridge(private val real: JniUpscalerBridge, private val scale: Int, private val tiles: Int) :
        NativeUpscalerBridge by real {
        val handles = ConcurrentLinkedQueue<Long>()

        override fun create(params: RawUpscalerParams): RawHandleResult {
            val out = LongArray(1)
            val status = KggmlUpscalerJni.nativeTestCreateStub(scale, out)
            if (status == UpscalerStatus.OK) handles += out[0]
            return RawHandleResult(status, out[0])
        }

        override fun upscale(upscaler: Long, input: RawImageInput, listener: UpscaleProgressListener?): RawImageResult =
            JniUpscalerBridge.imageResult { dims, pixels ->
                KggmlUpscalerJni.nativeTestSimulateUpscale(
                    upscaler,
                    input.pixels,
                    intArrayOf(input.width, input.height, input.channels),
                    tiles,
                    listener,
                    dims,
                    pixels,
                )
            }
    }

    private fun stubUpscaler(scale: Int, tiles: Int, holdAtTile: Int = -1): Pair<ImageUpscaler, StubJniBridge> = runBlocking {
        val bridge = StubJniBridge(JniUpscalerBridge(jvmUpscalerLoader::load), scale, tiles)
        val upscaler = ImageUpscaler.open(
            "/stub.pth",
            BackendConfig.CPU,
            ImageUpscalerOptions(),
            UpscalerBridgeHolder { if (holdAtTile >= 0) HoldAtTileBridge(bridge, holdAtTile) else bridge },
            { setOf(ComputeBackend.CPU_ONLY) },
            com.donfuldauer.kggml.core.SerialDispatcherFactory.Default,
        )
        upscaler to bridge
    }

    @Test
    fun aFailureInsideTheJniLayerDoesNotReportThePreviousError() {
        requireHooks()
        val handle = LongArray(1)
        assertEquals(UpscalerStatus.OK, KggmlUpscalerJni.nativeTestCreateStub(2, handle))
        try {
            fun upscale(pixels: ByteArray): Int =
                KggmlUpscalerJni.nativeUpscale(handle[0], pixels, intArrayOf(4, 4, 3), null, IntArray(3), arrayOfNulls(1))

            assertEquals(UpscalerStatus.INVALID_ARGUMENT, upscale(ByteArray(48)))
            assertTrue("no model" in KggmlUpscalerJni.nativeLastError().orEmpty(), KggmlUpscalerJni.nativeLastError())

            // The pixel count does not match 4x4x3: rejected before any kggml_upscaler call.
            assertEquals(UpscalerStatus.INVALID_ARGUMENT, upscale(ByteArray(47)))
            assertEquals("", KggmlUpscalerJni.nativeLastError())
        } finally {
            KggmlUpscalerJni.nativeFree(handle[0])
        }
    }

    @Test
    fun simulatedUpscaleHandsTheImageAndTileProgressThroughJni() {
        requireHooks()
        val before = KggmlUpscalerJni.nativeTestLiveObjects()
        val (upscaler, _) = stubUpscaler(scale = 2, tiles = 3)
        runBlocking {
            val input = FakeUpscalerBridge.rgb(5, 3)
            val events = upscaler.upscale(input).toList()
            assertEquals(listOf(0, 1, 2, 3), events.filterIsInstance<UpscaleEvent.Progress>().map { it.tile })
            val image = assertIs<UpscaleEvent.Completed>(events.last()).image
            assertEquals(10, image.width)
            assertEquals(6, image.height)
            val expected = FakeUpscalerBridge.nearest(RawImageInput.of(input), 10, 6, 3)
            assertContentEquals(expected, image.pixels)
            upscaler.closeAndAwait()
        }
        assertEquals(before, KggmlUpscalerJni.nativeTestLiveObjects(), "the stub upscaler was freed")
    }

    @Test
    fun abortThroughJniEndsWithACancelledError() {
        requireHooks()
        val (upscaler, _) = stubUpscaler(scale = 4, tiles = 6, holdAtTile = 2)
        runBlocking {
            val input = FakeUpscalerBridge.rgb(4, 4)
            // abortActiveUpscale from the progress callback (the upscaler thread, inside native code).
            var error: Throwable? = null
            try {
                upscaler.upscaleImage(input) { if (it.tile == 2) upscaler.abortActiveUpscale() }
            } catch (e: InferenceCancelledException) {
                error = e
            }
            assertIs<InferenceCancelledException>(error)
            assertTrue(error.message.orEmpty().contains("aborted at tile 2/6"), error.message)
            // Usable afterwards.
            assertEquals(16, upscaler.upscaleImage(input).width)
            upscaler.closeAndAwait()
        }
    }

    @Test
    fun invalidInputThroughJniIsTyped() {
        requireHooks()
        val (upscaler, bridge) = stubUpscaler(scale = 2, tiles = 0)
        runBlocking {
            // Dimensions that do not describe the array never reach the wrapper.
            val result = KggmlUpscalerJni.nativeUpscale(
                bridge.handles.single(),
                ByteArray(5),
                intArrayOf(2, 2, 3),
                null,
                IntArray(3),
                arrayOfNulls(1),
            )
            assertEquals(UpscalerStatus.INVALID_ARGUMENT, result)
            // A stub has no model: the real upscale entry point rejects it (typed, no crash).
            val error = KggmlUpscalerJni.nativeUpscale(
                bridge.handles.single(),
                ByteArray(12),
                intArrayOf(2, 2, 3),
                null,
                IntArray(3),
                arrayOfNulls(1),
            )
            assertEquals(UpscalerStatus.INVALID_ARGUMENT, error)
            val typed = runCatching { throw bridge.nativeError(error, "kggml_upscaler_upscale") }.exceptionOrNull()
            assertIs<InvalidInputException>(typed)
            upscaler.closeAndAwait()
        }
    }
}
