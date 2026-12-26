package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import java.io.File
import java.nio.file.Files
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * [NativeDiffusionEngineContract] on the JVM through the JNI bridge (`kggml_diffusion_jni` -> `kggml_diffusion` ->
 * shared ggml), plus JVM-only checks that drive a full [DiffusionEngine] through the real JNI bridge with the native
 * test hooks of the host build: a model-less stub context and the wrapper's simulated sampler, which runs the exact
 * native progress dispatch, latched abort, image hand-over and `kggml_diffusion_image_free` path of a real generation.
 *
 * Skipped unless Gradle found the host builds (`build/native/lib` + `build/native-diffusion/lib`); with
 * `-Pkggml.requireNative=true` a missing library is a failure instead.
 */
class JvmNativeDiffusionTest : NativeDiffusionEngineContract() {
    private val requireNative = System.getProperty("kggml.test.requireNative").toBoolean()
    private val tempDir: File = Files.createTempDirectory("kggml-diffusion-test").toFile().apply { deleteOnExit() }

    override fun writeTempFile(prefix: String, bytes: ByteArray): String =
        File.createTempFile(prefix, ".gguf", tempDir).apply {
            deleteOnExit()
            writeBytes(bytes)
        }.absolutePath

    override fun deleteFile(path: String) {
        File(path).delete()
    }

    override fun directoryPath(): String = tempDir.absolutePath

    @BeforeTest
    fun requireNativeLibrary() {
        val present = System.getProperty("kggml.diffusion.native.path") != null
        if (requireNative) assertTrue(present, "-Pkggml.requireNative=true but the diffusion host build was not found")
        assumeTrue(present, "native diffusion host build not found; run kggml-diffusion/native/scripts/build-host.sh")
    }

    private fun requireHooks() {
        val available = KggmlDiffusionJni.nativeTestHooksAvailable()
        if (requireNative) assertTrue(available, "-Pkggml.requireNative=true but the host build has no KGGML_DIFFUSION_TEST_HOOKS")
        assumeTrue(available, "host build without KGGML_DIFFUSION_TEST_HOOKS")
    }

    /**
     * The real JNI bridge, except that contexts are model-less stubs and generation runs the native simulated sampler
     * (both through the JNI test entry points). [blockAtStep] makes the progress listener wait (on the generating
     * thread, inside native code) until the context's abort flag is latched, like a long denoising step.
     */
    private class StubJniBridge(private val real: JniDiffusionBridge) : NativeDiffusionBridge by real {
        private val blocked = java.util.concurrent.atomic.AtomicBoolean(false)

        @Volatile var blockAtStep: Int = -1
            set(value) {
                blocked.set(false)
                field = value
            }
        val isBlockedAtStep: Boolean get() = blocked.get()
        val contexts = java.util.concurrent.ConcurrentLinkedQueue<Long>()

        override fun contextCreate(params: RawContextParams): RawHandleResult {
            val out = LongArray(1)
            val status = KggmlDiffusionJni.nativeTestContextCreateStub(out)
            if (status == DiffusionStatus.OK) contexts += out[0]
            return RawHandleResult(status, out[0])
        }

        override fun contextInfo(context: Long): RawContextInfo {
            val info = real.contextInfo(context)
            check(info.status == DiffusionStatus.OK && !info.supportsImageGeneration) { "stub info: $info" }
            return info.copy(supportsImageGeneration = true)
        }

        override fun generate(context: Long, params: RawGenerateParams, listener: DiffusionProgressListener?): RawImageResult {
            val blocking = listener?.let { inner ->
                object : DiffusionProgressListener {
                    override fun onProgress(phase: Int, step: Int, totalSteps: Int, secondsPerStep: Float, imageIndex: Int) {
                        inner.onProgress(phase, step, totalSteps, secondsPerStep, imageIndex)
                        if (step == blockAtStep) {
                            blocked.set(true)
                            val deadline = System.nanoTime() + 10_000_000_000L
                            while (!real.abortRequested(context) && System.nanoTime() < deadline) Thread.onSpinWait()
                        }
                    }

                    override fun onPreview(step: Int, totalSteps: Int, width: Int, height: Int, pixels: ByteArray, imageIndex: Int) =
                        inner.onPreview(step, totalSteps, width, height, pixels, imageIndex)

                    override fun onImage(index: Int, seed: Long, width: Int, height: Int, pixels: ByteArray) =
                        inner.onImage(index, seed, width, height, pixels)
                }
            }
            val preview = intArrayOf(params.previewMode, params.previewInterval, if (params.previewNoisy) 1 else 0)
            return JniDiffusionBridge.imageResult { dims, pixels ->
                KggmlDiffusionJni.nativeTestSimulateGenerate(
                    context,
                    0,
                    params.sampleSteps,
                    0,
                    params.width,
                    params.height,
                    params.count,
                    preview,
                    blocking,
                    dims,
                    pixels,
                )
            }
        }
    }

    private val bridge by lazy { StubJniBridge(createPlatformDiffusionBridge() as JniDiffusionBridge) }

    /** Every engine a test opened: [releaseEngines] waits for their native release before the next test starts. */
    private val opened = java.util.Collections.synchronizedList(mutableListOf<DiffusionEngine>())

    private suspend fun stubEngine(): DiffusionEngine = DiffusionEngine.open(
        DiffusionModelFiles(modelPath = "/stub.gguf"),
        BackendConfig.CPU,
        DiffusionEngineOptions(),
        DiffusionBridgeHolder { bridge },
        { setOf(ComputeBackend.CPU_ONLY) },
        SerialDispatcherFactory.Default,
    ).also { opened += it }

    /**
     * `close()` (and `use {}`) frees the native context on the engine thread after it returns, so without this wait a
     * later test's live-object baseline could still count a context of an earlier test.
     */
    @AfterTest
    fun releaseEngines(): Unit = runBlocking {
        val engines = synchronized(opened) { opened.toList().also { opened.clear() } }
        engines.forEach { withTimeout(10_000) { it.closeAndAwait() } }
    }

    private val params = DiffusionGenerationParams(prompt = "simulated", width = 40, height = 24, sampleSteps = 6)

    /** pixel (x, y) = {x & 255, y & 255, (x + y) & 255}: kggml_diffusion_test_simulate_generate()'s gradient. */
    private fun gradient(width: Int, height: Int) = ByteArray(width * height * 3).also { out ->
        for (y in 0 until height) {
            for (x in 0 until width) {
                val i = (y * width + x) * 3
                out[i] = (x and 255).toByte()
                out[i + 1] = (y and 255).toByte()
                out[i + 2] = ((x + y) and 255).toByte()
            }
        }
    }

    private suspend fun awaitLive(expected: Long) = withTimeout(10_000) {
        while (KggmlDiffusionJni.nativeTestLiveObjects() != expected) delay(5)
    }

    @Test
    fun aFailureInsideTheJniLayerDoesNotReportThePreviousError() {
        requireHooks()
        val handle = LongArray(1)
        assertEquals(DiffusionStatus.OK, KggmlDiffusionJni.nativeTestContextCreateStub(handle))
        try {
            fun generate(ints: IntArray): Int = KggmlDiffusionJni.nativeGenerate(
                handle[0], "p".encodeToByteArray(), null, ints, FloatArray(KggmlDiffusionJni.GENERATE_FLOAT_COUNT) { 1f }, 1L,
                null, null, null, null, null, null, IntArray(KggmlDiffusionJni.IMAGE_DIMS_COUNT), arrayOfNulls(1),
            )

            // width, height, steps, ...: 7x7 is rejected by kggml_diffusion_generate().
            assertEquals(
                DiffusionStatus.INVALID_ARGUMENT,
                generate(
                    IntArray(KggmlDiffusionJni.GENERATE_INT_COUNT).also {
                        it[0] = 7
                        it[1] =
                            7
                        it[2] = 1
                        it[14] = 1
                        it[16] = 1
                    },
                ),
            )
            assertTrue("7x7" in KggmlDiffusionJni.nativeLastError().orEmpty(), KggmlDiffusionJni.nativeLastError())

            // Too few parameters: rejected before any kggml_diffusion call.
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, generate(IntArray(2)))
            assertEquals("", KggmlDiffusionJni.nativeLastError())
        } finally {
            KggmlDiffusionJni.nativeContextFree(handle[0])
        }
    }

    @Test
    fun progressAndTheRgbImageCrossTheJniBridge() = nativeTest {
        requireHooks()
        stubEngine().use { engine ->
            // The native stub (no model) reports the multiple-of-8 lower bound through the JNI info array (#304).
            assertEquals(DiffusionGenerationParams.DIMENSION_MULTIPLE, engine.modelInfo.dimensionMultiple)
            val events = engine.generate(params).toList()
            val progress = events.dropLast(1).map { assertIs<DiffusionEvent.Progress>(it) }
            assertEquals((0..6).toList(), progress.map { it.step })
            assertTrue(progress.all { it.totalSteps == 6 && it.phase == DiffusionPhase.DENOISING })
            val image = assertIs<DiffusionEvent.Completed>(events.last()).image
            assertEquals(40, image.width)
            assertEquals(24, image.height)
            assertEquals(3, image.channels)
            assertContentEquals(gradient(40, 24), image.pixels)
            // Large enough that a missing free would be obvious under a leak checker; repeated to exercise reuse.
            repeat(3) {
                assertEquals(
                    gradient(512, 512).size,
                    engine.generateImage(params.copy(width = 512, height = 512, sampleSteps = 1)).pixels.size,
                )
            }
        }
    }

    @Test
    fun cancellingTheCollectorAbortsNativeGenerationAtTheNextStep() = nativeTest {
        requireHooks()
        val baseline = KggmlDiffusionJni.nativeTestLiveObjects()
        stubEngine().use { engine ->
            assertEquals(baseline + 1, KggmlDiffusionJni.nativeTestLiveObjects())
            bridge.blockAtStep = 2
            val received = java.util.concurrent.ConcurrentLinkedQueue<DiffusionEvent>()
            val job = launch(Dispatchers.Default) { engine.generate(params).collect { received += it } }
            withTimeout(10_000) { while (!(engine.isGenerating && bridge.isBlockedAtStep && received.size == 3)) delay(1) }
            job.cancelAndJoin()
            assertEquals(listOf(0, 1, 2), received.map { assertIs<DiffusionEvent.Progress>(it).step })
            assertFalse(engine.isGenerating)
            // The latched abort is cleared before the next generation; the context is reused.
            bridge.blockAtStep = -1
            assertContentEquals(gradient(40, 24), engine.generateImage(params).pixels)
        }
        awaitLive(baseline)
    }

    @Test
    fun abortActiveGenerationReportsTheNativeStepItStoppedAt() = nativeTest {
        requireHooks()
        stubEngine().use { engine ->
            bridge.blockAtStep = 3
            val events = async { engine.generate(params).toList() }
            withTimeout(10_000) { while (!(engine.isGenerating && bridge.isBlockedAtStep)) delay(1) }
            assertTrue(engine.abortActiveGeneration())
            val all = events.await()
            assertEquals(listOf(0, 1, 2, 3), all.dropLast(1).map { assertIs<DiffusionEvent.Progress>(it).step })
            val error = assertIs<InferenceCancelledException>(assertIs<DiffusionEvent.Error>(all.last()).exception)
            assertTrue(error.message!!.contains("KGGML_STATUS_CANCELLED"), error.message)
            assertTrue(error.message!!.contains("step 3/6"), error.message)
        }
    }

    @Test
    fun closeDuringGenerationAbortsAndFreesTheNativeContext() = nativeTest {
        requireHooks()
        val baseline = KggmlDiffusionJni.nativeTestLiveObjects()
        val engine = stubEngine()
        bridge.blockAtStep = 1
        val events = async { engine.generate(params).toList() }
        withTimeout(10_000) { while (!(engine.isGenerating && bridge.isBlockedAtStep)) delay(1) }
        engine.close()
        engine.close()
        assertIs<InferenceCancelledException>(assertIs<DiffusionEvent.Error>(events.await().last()).exception)
        awaitLive(baseline)
    }

    @Test
    fun closeAndAwaitReturnsOnlyAfterTheNativeContextIsFreed() = nativeTest {
        requireHooks()
        val baseline = KggmlDiffusionJni.nativeTestLiveObjects()
        repeat(LOAD_CLOSE_ITERATIONS) {
            val engine = stubEngine()
            assertEquals(baseline + 1, KggmlDiffusionJni.nativeTestLiveObjects())
            assertContentEquals(gradient(40, 24), engine.generateImage(params).pixels)
            engine.closeAndAwait()
            // #240: no polling, kggml_diffusion_context_free has run when closeAndAwait() returns.
            assertEquals(baseline, KggmlDiffusionJni.nativeTestLiveObjects())
        }

        // Closing during a generation: the release follows once the aborted generation has left native code.
        val engine = stubEngine()
        bridge.blockAtStep = 1
        val events = async { engine.generate(params).toList() }
        withTimeout(10_000) { while (!(engine.isGenerating && bridge.isBlockedAtStep)) delay(1) }
        engine.closeAndAwait()
        assertEquals(baseline, KggmlDiffusionJni.nativeTestLiveObjects())
        assertIs<InferenceCancelledException>(assertIs<DiffusionEvent.Error>(events.await().last()).exception)
    }

    @Test
    fun concurrentEnginesEachOwnAContextAndAllAreReleased() = nativeTest {
        requireHooks()
        val baseline = KggmlDiffusionJni.nativeTestLiveObjects()
        val engines = List(3) { stubEngine() }
        assertEquals(baseline + 3, KggmlDiffusionJni.nativeTestLiveObjects())
        val images = engines.map { engine -> async { engine.generateImage(params) } }.awaitAll()
        images.forEach { assertContentEquals(gradient(40, 24), it.pixels) }
        engines.forEach { it.close() }
        awaitLive(baseline)
    }

    @Test
    fun realGenerateOnAModelLessContextIsATypedInvalidInput() = nativeTest {
        requireHooks()
        val real = createPlatformDiffusionBridge()
        val out = LongArray(1)
        assertEquals(DiffusionStatus.OK, KggmlDiffusionJni.nativeTestContextCreateStub(out))
        try {
            val steps = java.util.concurrent.atomic.AtomicInteger()
            val result = real.generate(out[0], params.toRaw(), DiffusionProgressListener { _, _, _, _, _ -> steps.incrementAndGet() })
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, result.status)
            assertTrue(real.lastError().contains("context has no model"), real.lastError())
            assertEquals(0, steps.get())
            assertIs<InvalidInputException>(real.nativeError(result.status, "kggml_diffusion_generate"))
            // Abort flag round-trip through JNI.
            assertFalse(real.abortRequested(out[0]))
            real.requestAbort(out[0])
            assertTrue(real.abortRequested(out[0]))
            real.clearAbort(out[0])
            assertFalse(real.abortRequested(out[0]))
        } finally {
            real.contextFree(out[0])
        }
        real.contextFree(0L) // NULL is a no-op
    }

    @Test
    fun aThrowingProgressListenerLatchesAnAbortInsteadOfCrossingJni() = nativeTest {
        requireHooks()
        val out = LongArray(1)
        assertEquals(DiffusionStatus.OK, KggmlDiffusionJni.nativeTestContextCreateStub(out))
        try {
            val calls = java.util.concurrent.atomic.AtomicInteger()
            val listener = DiffusionProgressListener { _, step, _, _, _ ->
                calls.incrementAndGet()
                if (step == 2) throw IllegalStateException("listener bug")
            }
            val result = JniDiffusionBridge.imageResult { dims, pixels ->
                KggmlDiffusionJni.nativeTestSimulateGenerate(out[0], 0, 6, 0, 16, 16, 1, null, listener, dims, pixels)
            }
            assertEquals(DiffusionStatus.CANCELLED, result.status)
            assertEquals(3, calls.get(), "no progress point is delivered after the throwing one")
            assertEquals(0, result.pixels.size)
        } finally {
            KggmlDiffusionJni.nativeContextFree(out[0])
        }
    }

    @Test
    fun invalidJniArgumentsAreRejectedWithoutCrashing() {
        requireHooks()
        assertEquals(DiffusionStatus.INVALID_ARGUMENT, KggmlDiffusionJni.nativeContextCreate(arrayOfNulls(2), IntArray(10), LongArray(1)))
        assertEquals(DiffusionStatus.INVALID_ARGUMENT, KggmlDiffusionJni.nativeContextInfo(0L, IntArray(1)))
        assertEquals(DiffusionStatus.INVALID_ARGUMENT, KggmlDiffusionJni.nativeContextInfo(0L, IntArray(7)))
        assertEquals(
            DiffusionStatus.INVALID_ARGUMENT,
            KggmlDiffusionJni.nativeGenerate(
                0L, "x".encodeToByteArray(), null,
                IntArray(
                    2,
                ),
                FloatArray(KggmlDiffusionJni.GENERATE_FLOAT_COUNT), -1L, null, null, null, null, null, null,
                IntArray(KggmlDiffusionJni.IMAGE_DIMS_COUNT), arrayOfNulls(1),
            ),
        )
        assertEquals(
            DiffusionStatus.INVALID_ARGUMENT,
            KggmlDiffusionJni.nativeGenerate(
                0L, "x".encodeToByteArray(), null,
                IntArray(
                    KggmlDiffusionJni.GENERATE_INT_COUNT,
                ),
                FloatArray(KggmlDiffusionJni.GENERATE_FLOAT_COUNT), -1L, null, null, null, null, null, null,
                IntArray(KggmlDiffusionJni.IMAGE_DIMS_COUNT), arrayOfNulls(1),
            ),
            "NULL context",
        )
    }

    /** Runs [block] on a fresh stub context and frees it afterwards. */
    private inline fun <T> withStub(block: (Long) -> T): T {
        val out = LongArray(1)
        assertEquals(DiffusionStatus.OK, KggmlDiffusionJni.nativeTestContextCreateStub(out))
        try {
            return block(out[0])
        } finally {
            KggmlDiffusionJni.nativeContextFree(out[0])
        }
    }

    @Test
    fun phasesArriveThroughTheListenerInOrder() = nativeTest {
        requireHooks()
        withStub { ctx ->
            val seen = java.util.concurrent.ConcurrentLinkedQueue<Pair<Int, Int>>()
            val listener = DiffusionProgressListener { phase, step, _, _, _ -> seen += phase to step }
            val result = JniDiffusionBridge.imageResult { dims, pixels ->
                KggmlDiffusionJni.nativeTestSimulateGenerate(ctx, 2, 3, 1, 8, 8, 1, null, listener, dims, pixels)
            }
            assertEquals(DiffusionStatus.OK, result.status)
            val (e, d, v) = Triple(DiffusionNativePhase.VAE_ENCODE, DiffusionNativePhase.DENOISING, DiffusionNativePhase.VAE_DECODE)
            assertEquals(listOf(e to 0, e to 1, e to 2, d to 0, d to 1, d to 2, d to 3, v to 0, v to 1), seen.toList())
            // And through the engine's tracker.
            val tracker = DiffusionProgressTracker()
            assertEquals(
                listOf(DiffusionPhase.VAE_ENCODE_TILES, DiffusionPhase.DENOISING, DiffusionPhase.VAE_TILES),
                seen.mapNotNull { (phase, step) -> tracker.onProgress(phase, step, 3, 0f)?.phase }.distinct(),
            )
        }
    }

    @Test
    fun imageToImageArgumentErrorsComeFromTheRealNativeGenerate() = nativeTest {
        requireHooks()
        val real = createPlatformDiffusionBridge()
        val p = DiffusionGenerationParams(prompt = "x", width = 16, height = 8, sampleSteps = 2)
        val init = DiffusionImage(16, 8, 3, ByteArray(16 * 8 * 3))
        fun generate(ctx: Long, i2i: DiffusionImageToImageParams): Pair<Int, String> {
            val result = real.generate(ctx, p.toRaw(i2i), null)
            return result.status to real.lastError()
        }
        withStub { ctx ->
            // A context without the VAE encoder: rejected before upstream could GGML_ASSERT and abort the process.
            val (status, message) = generate(ctx, DiffusionImageToImageParams(init))
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, status)
            assertTrue("vae_decode_only" in message, message)
            assertIs<InvalidInputException>(real.nativeError(status, "kggml_diffusion_generate"))
            val info = IntArray(KggmlDiffusionJni.CONTEXT_INFO_COUNT)
            assertEquals(DiffusionStatus.OK, KggmlDiffusionJni.nativeContextInfo(ctx, info))
            assertEquals(0, info[6], "vae_encoder")

            assertEquals(DiffusionStatus.OK, KggmlDiffusionJni.nativeTestSetVaeEncoder(ctx, 1))
            assertEquals(DiffusionStatus.OK, KggmlDiffusionJni.nativeContextInfo(ctx, info))
            assertEquals(1, info[6], "vae_encoder")
            // Well-formed now: the stub has no model, which is the next check.
            assertTrue("context has no model" in generate(ctx, DiffusionImageToImageParams(init, strength = 0.3f)).second)
            // Init image of another size than the request (the Kotlin check is bypassed through the raw bridge).
            val small = DiffusionImage(8, 8, 3, ByteArray(8 * 8 * 3))
            val (sizeStatus, sizeMessage) = generate(ctx, DiffusionImageToImageParams(small))
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, sizeStatus)
            assertTrue("init_image must be exactly 16x8" in sizeMessage, sizeMessage)
            // Mask channel / size errors arrive as raw inputs the Kotlin constructor would reject.
            val rgbMask = RawImageInput(16, 8, 3, ByteArray(16 * 8 * 3))
            val badChannels = real.generate(ctx, p.toRaw(DiffusionImageToImageParams(init)).copy(mask = rgbMask), null)
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, badChannels.status)
            assertTrue("mask_image must have 1 channel" in real.lastError(), real.lastError())
            val smallMask = RawImageInput(8, 8, 1, ByteArray(64))
            val badSize = real.generate(ctx, p.toRaw(DiffusionImageToImageParams(init)).copy(mask = smallMask), null)
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, badSize.status)
            assertTrue("mask_image must be the init_image's size" in real.lastError(), real.lastError())
            // Strength outside (0, 1].
            val strong = real.generate(ctx, p.toRaw(DiffusionImageToImageParams(init)).copy(strength = 1.5f), null)
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, strong.status)
            assertTrue("strength" in real.lastError(), real.lastError())
            // Dimensions that do not describe the array are refused by the JNI layer itself.
            val lying = real.generate(ctx, p.toRaw().copy(initImage = RawImageInput(16, 8, 3, ByteArray(5))), null)
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, lying.status)
        }
    }

    @Test
    fun loraArgumentErrorsComeFromTheRealNativeGenerate() = nativeTest {
        requireHooks()
        val real = createPlatformDiffusionBridge()
        val raw = DiffusionGenerationParams(prompt = "x", width = 16, height = 8, sampleSteps = 2).toRaw()
        val dir = java.nio.file.Files.createTempDirectory("kggml-lora")
        try {
            val missing = dir.resolve("missing.safetensors").toString()
            val empty = dir.resolve("empty.safetensors").also { java.nio.file.Files.write(it, ByteArray(0)) }.toString()
            val present = dir.resolve("style.safetensors").also { java.nio.file.Files.write(it, ByteArray(64)) }.toString()
            withStub { ctx ->
                fun generate(vararg loras: RawLora): Pair<Int, String> {
                    val result = real.generate(ctx, raw.copy(loras = loras.toList()), null)
                    return result.status to real.lastError()
                }
                val (missingStatus, missingMessage) = generate(RawLora(missing, 1f))
                assertEquals(DiffusionStatus.INVALID_ARGUMENT, missingStatus)
                assertTrue("does not exist" in missingMessage && missing in missingMessage, missingMessage)
                assertIs<InvalidInputException>(real.nativeError(missingStatus, "kggml_diffusion_generate"))
                assertTrue("is empty" in generate(RawLora(empty, 1f)).second)
                assertTrue("is not a regular file" in generate(RawLora(dir.toString(), 1f)).second)
                assertTrue("must be finite" in generate(RawLora(present, Float.NaN)).second)
                assertTrue("more than once" in generate(RawLora(present, 1f), RawLora(present, 0.5f)).second)
                // Well-formed: the stub has no model, which is the next check (the file's contents are checked against it).
                assertTrue("context has no model" in generate(RawLora(present, 0.7f)).second)
            }
            // Path and weight arrays of different lengths are refused by the JNI layer itself.
            withStub { ctx ->
                val status = KggmlDiffusionJni.nativeGenerate(
                    ctx, "x".encodeToByteArray(), null, IntArray(KggmlDiffusionJni.GENERATE_INT_COUNT),
                    FloatArray(KggmlDiffusionJni.GENERATE_FLOAT_COUNT), -1L, null, null, null,
                    arrayOf(present.encodeToByteArray()), FloatArray(2), null,
                    IntArray(KggmlDiffusionJni.IMAGE_DIMS_COUNT), arrayOfNulls(1),
                )
                assertEquals(DiffusionStatus.INVALID_ARGUMENT, status)
            }
        } finally {
            dir.toFile().deleteRecursively()
        }
    }

    @Test
    fun failedNativeLoadsLeakNoContext() = nativeTest {
        requireHooks()
        val baseline = KggmlDiffusionJni.nativeTestLiveObjects()
        assertFailsWith<ModelLoadException> { DiffusionEngine(directoryPath() + "/missing.safetensors", BackendConfig.CPU) }
        assertEquals(baseline, KggmlDiffusionJni.nativeTestLiveObjects())
    }

    @Test
    fun jvmLoaderRequiresBothLibrariesInAnExplicitDirectory() {
        val e = assertFailsWith<UnsatisfiedLinkError> { jvmDiffusionLoader.resolveDirectoryLibraries(tempDir) }
        assertTrue(e.message!!.contains(System.mapLibraryName("kggml_diffusion")), e.message)
        assertEquals(listOf("kggml_diffusion", "kggml_diffusion_jni"), jvmDiffusionLoader.loadOrder)
    }

    /** pixel (x, y) of a simulated projection preview of [step]: {step, x / 8, y / 8} (latent frame scaled up by 8). */
    private fun previewPixels(step: Int, width: Int, height: Int) = ByteArray(width * height * 3).also { out ->
        for (y in 0 until height) {
            for (x in 0 until width) {
                val i = (y * width + x) * 3
                out[i] = step.toByte()
                out[i + 1] = (x / 8).toByte()
                out[i + 2] = (y / 8).toByte()
            }
        }
    }

    /** One preview the raw listener received: step, total, width, height, pixels. */
    private class RawPreview(val step: Int, val total: Int, val width: Int, val height: Int, val pixels: ByteArray)

    private fun recordingListener(into: MutableList<RawPreview>, progress: MutableList<Int>? = null) =
        object : DiffusionProgressListener {
            override fun onProgress(phase: Int, step: Int, totalSteps: Int, secondsPerStep: Float, imageIndex: Int) {
                progress?.add(step)
            }

            override fun onPreview(step: Int, totalSteps: Int, width: Int, height: Int, pixels: ByteArray, imageIndex: Int) {
                into += RawPreview(step, totalSteps, width, height, pixels)
            }
        }

    @Test
    fun projectionPreviewsCrossJniAtTheRequestedIntervalWithTheRequestSize() = nativeTest {
        requireHooks()
        withStub { ctx ->
            val previews = mutableListOf<RawPreview>()
            val progress = mutableListOf<Int>()
            val raw = params.copy(preview = DiffusionPreview(DiffusionPreviewMode.PROJECTION, everySteps = 2)).toRaw()
            val result = bridge.generate(ctx, raw, recordingListener(previews, progress))
            assertEquals(DiffusionStatus.OK, result.status)
            assertEquals(listOf(2, 4, 6), previews.map { it.step })
            previews.forEach { p ->
                assertEquals(6, p.total)
                assertEquals(40 to 24, p.width to p.height, "scaled up from the 5x3 latent frame to the request size")
                assertContentEquals(previewPixels(p.step, 40, 24), p.pixels)
            }
            assertEquals((0..6).toList(), progress, "previews do not disturb the progress points")
            // The noisy-input previews are a separate choice, at the same interval.
            previews.clear()
            assertEquals(
                DiffusionStatus.OK,
                bridge.generate(ctx, raw.copy(previewNoisy = true, previewInterval = 3), recordingListener(previews)).status,
            )
            assertEquals(listOf(3, 6), previews.map { it.step })
            // No listener, no previews and no failure.
            assertEquals(DiffusionStatus.OK, bridge.generate(ctx, raw, null).status)
        }
    }

    @Test
    fun previewsReachTheFlowOnlyWhenRequested() = nativeTest {
        requireHooks()
        stubEngine().use { engine ->
            assertTrue(engine.generate(params).toList().none { it is DiffusionEvent.Preview }, "no previews by default")
            val events = engine.generate(params.copy(preview = DiffusionPreview(everySteps = 2))).toList()
            val previews = events.filterIsInstance<DiffusionEvent.Preview>()
            // A collector that lags may miss older previews (newest wins), never the last one.
            assertTrue(previews.isNotEmpty() && previews.last().step == 6, "previews: ${previews.map { it.step }}")
            assertTrue(previews.map { it.step }.all { it in setOf(2, 4, 6) }, "previews: ${previews.map { it.step }}")
            assertEquals(previews.map { it.step }.sorted().distinct(), previews.map { it.step })
            previews.forEach { assertContentEquals(previewPixels(it.step, 40, 24), it.image.pixels) }
            assertIs<DiffusionEvent.Completed>(events.last())
            assertEquals((0..6).toList(), events.filterIsInstance<DiffusionEvent.Progress>().map { it.step })
        }
    }

    @Test
    fun cancellationStillWorksWithPreviews() = nativeTest {
        requireHooks()
        stubEngine().use { engine ->
            bridge.blockAtStep = 3
            val events = async { engine.generate(params.copy(preview = DiffusionPreview())).toList() }
            withTimeout(10_000) { while (!(engine.isGenerating && bridge.isBlockedAtStep)) delay(1) }
            assertTrue(engine.abortActiveGeneration())
            val all = events.await()
            assertIs<InferenceCancelledException>(assertIs<DiffusionEvent.Error>(all.last()).exception)
            assertTrue(all.filterIsInstance<DiffusionEvent.Preview>().all { it.step <= 3 })
            bridge.blockAtStep = -1
        }
    }

    @Test
    fun aThrowingPreviewListenerLatchesAnAbortAndBadPreviewArgumentsAreTyped() = nativeTest {
        requireHooks()
        val real = createPlatformDiffusionBridge()
        withStub { ctx ->
            val progress = java.util.concurrent.atomic.AtomicInteger()
            val listener = object : DiffusionProgressListener {
                override fun onProgress(phase: Int, step: Int, totalSteps: Int, secondsPerStep: Float, imageIndex: Int) {
                    progress.incrementAndGet()
                }

                override fun onPreview(step: Int, totalSteps: Int, width: Int, height: Int, pixels: ByteArray, imageIndex: Int) =
                    throw IllegalStateException("preview listener bug")
            }
            val result = JniDiffusionBridge.imageResult { dims, pixels ->
                KggmlDiffusionJni.nativeTestSimulateGenerate(ctx, 0, 6, 0, 16, 16, 1, intArrayOf(1, 2, 0), listener, dims, pixels)
            }
            assertEquals(DiffusionStatus.CANCELLED, result.status)
            assertEquals(2, progress.get(), "steps 0 and 1 only: the preview of step 2 threw")
            KggmlDiffusionJni.nativeClearAbort(ctx)

            val p = params.copy(preview = DiffusionPreview()).toRaw()
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, real.generate(ctx, p.copy(previewInterval = 0), null).status)
            assertTrue("preview_interval" in real.lastError(), real.lastError())
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, real.generate(ctx, p.copy(previewMode = 9), null).status)
            assertTrue("preview_mode" in real.lastError(), real.lastError())
            val tae = real.generate(ctx, p.copy(previewMode = DiffusionPreviewMode.TAESD.nativeValue), null)
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, tae.status)
            assertTrue("taesd_path" in real.lastError(), real.lastError())
            assertIs<InvalidInputException>(real.nativeError(tae.status, "kggml_diffusion_generate"))
        }
    }

    /**
     * Contexts run stable-diffusion.cpp's real `generate_image()` on a fake model whose image depends on the seed (#422).
     * A `controlNetPath` is loaded with the real ControlNet loader (#419).
     */
    private class ImageModelBridge(private val real: NativeDiffusionBridge) : NativeDiffusionBridge by real {
        override fun contextCreate(params: RawContextParams): RawHandleResult {
            val out = LongArray(1)
            val status = KggmlDiffusionJni.nativeTestContextCreateImageModel(out)
            val controlNet = params.paths.last()
            if (status != DiffusionStatus.OK || controlNet == null) return RawHandleResult(status, out[0])
            val loaded = KggmlDiffusionJni.nativeTestLoadControlNet(out[0], controlNet.encodeToByteArray(), CONTROL_NET_SD1)
            // Freeing keeps the thread's last error, which names the reason.
            if (loaded != DiffusionStatus.OK) KggmlDiffusionJni.nativeContextFree(out[0])
            return RawHandleResult(loaded, if (loaded == DiffusionStatus.OK) out[0] else 0L)
        }
    }

    private suspend fun imageModelEngine(model: DiffusionModelFiles): DiffusionEngine = DiffusionEngine.open(
        model,
        BackendConfig.CPU,
        DiffusionEngineOptions(),
        DiffusionBridgeHolder { ImageModelBridge(createPlatformDiffusionBridge()) },
        { setOf(ComputeBackend.CPU_ONLY) },
        SerialDispatcherFactory.Default,
    ).also { opened += it }

    private fun writeControlNet(variant: Int): String {
        val path = File.createTempFile("kggml-control-", ".gguf", tempDir).apply { deleteOnExit() }.absolutePath
        assertEquals(DiffusionStatus.OK, KggmlDiffusionJni.nativeTestWriteControlNet(path.encodeToByteArray(), variant))
        return path
    }

    @Test
    fun aControlNetSteersTheImageAndStrengthZeroEqualsNoControl() = nativeTest {
        requireHooks()
        val files = DiffusionModelFiles(modelPath = "/image-model.gguf", controlNetPath = writeControlNet(CONTROL_NET_SD1))
        imageModelEngine(files).use { engine ->
            val request = DiffusionGenerationParams(prompt = "a sketch", width = 64, height = 64, sampleSteps = 3, seed = 42)
            val photo = DiffusionImage(64, 64, 3, ByteArray(64 * 64 * 3) { if (it / 3 % 64 in 16 until 48) 255.toByte() else 0 })
            val edges = DiffusionImages.cannyEdges(photo)
            val before = edges.pixels.copyOf()
            val plain = engine.generateImage(request)
            assertEquals(plain, engine.generateImage(request.copy(control = DiffusionControl(edges, strength = 0f))))
            val steered = engine.generateImage(request.copy(control = DiffusionControl(edges)))
            assertNotEquals(plain, steered)
            assertEquals(steered, engine.generateImage(request.copy(control = DiffusionControl(edges))))
            assertNotEquals(steered, engine.generateImage(request.copy(control = DiffusionControl(edges, strength = 0.3f))))
            assertNotEquals(steered, engine.generateImage(request.copy(control = DiffusionControl(photo))))
            assertEquals(steered, engine.generateImages(request.copy(control = DiffusionControl(edges), count = 2)).first())
            assertContentEquals(before, edges.pixels)
        }
    }

    @Test
    fun aControlNetForAnotherModelFailsTheLoadTyped() = nativeTest {
        requireHooks()
        for ((variant, reason) in listOf(CONTROL_NET_SD2 to "does not fit this model", CONTROL_NET_DIFFUSERS to "diffusers layout")) {
            val path = writeControlNet(variant)
            val e = assertFailsWith<ModelLoadException> {
                imageModelEngine(DiffusionModelFiles(modelPath = "/image-model.gguf", controlNetPath = path))
            }
            assertTrue(reason in e.message!! && path in e.message!!, e.message)
        }
    }

    @Test
    fun badControlAndCannyArgumentsAreTypedByTheNativeLayer() = nativeTest {
        requireHooks()
        val real = createPlatformDiffusionBridge()
        val pixels = RawImageInput(8, 8, 3, ByteArray(192))
        withStub { ctx ->
            val raw = params.toRaw()
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, real.generate(ctx, raw.copy(controlImage = pixels), null).status)
            assertTrue("control_net_path" in real.lastError(), real.lastError())
            // Dimensions that do not describe the array never reach the native call.
            val lying = raw.copy(controlImage = RawImageInput(16, 8, 3, ByteArray(5)))
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, real.generate(ctx, lying, null).status)
        }
        val canny = RawCannyParams(0.08f, 0.08f, 0.8f, 1f, false)
        assertEquals(DiffusionStatus.OK, real.cannyEdges(pixels, canny, ByteArray(192)))
        assertEquals(DiffusionStatus.INVALID_ARGUMENT, real.cannyEdges(pixels, canny, ByteArray(191)))
        assertEquals(DiffusionStatus.INVALID_ARGUMENT, real.cannyEdges(RawImageInput(9, 8, 3, ByteArray(192)), canny, ByteArray(192)))
        assertEquals(DiffusionStatus.INVALID_ARGUMENT, real.cannyEdges(pixels, canny.copy(weak = 1f), ByteArray(192)))
        assertIs<InvalidInputException>(real.nativeError(DiffusionStatus.INVALID_ARGUMENT, "kggml_diffusion_canny_edges"))
    }

    @Test
    fun imageIOfABatchEqualsASingleGenerationWithSeedPlusI() = nativeTest {
        requireHooks()
        imageModelEngine(DiffusionModelFiles(modelPath = "/image-model.gguf")).use { engine ->
            val request = DiffusionGenerationParams(prompt = "a batch", width = 64, height = 64, sampleSteps = 3, seed = 42)
            val events = engine.generate(request.copy(count = 3)).toList()
            val ready = events.filterIsInstance<DiffusionEvent.ImageReady>()
            assertEquals(listOf(0 to 42L, 1 to 43L, 2 to 44L), ready.map { it.index to it.seed }, "events: $events")
            assertEquals(ready.map { it.image }, assertIs<DiffusionEvent.Completed>(events.last()).images)
            val singles = ready.map { engine.generateImage(request.copy(seed = it.seed)) }
            ready.zip(singles).forEach { (batch, single) ->
                assertContentEquals(single.pixels, batch.image.pixels, "image ${batch.index}")
            }
            assertEquals(3, singles.map { it.pixels.toList() }.distinct().size, "the fake model's image depends on the seed")
            assertEquals(singles, engine.generateImages(request.copy(count = 3)))
        }
    }

    @Test
    fun aBatchArrivesImageByImageAndCanBeCancelledBetweenSteps() = nativeTest {
        requireHooks()
        stubEngine().use { engine ->
            val events = engine.generate(params.copy(count = 3)).toList()
            val ready = events.filterIsInstance<DiffusionEvent.ImageReady>()
            // The simulated sampler always picks a random first seed; the images follow it.
            assertEquals(List(3) { it to ready.first().seed + it }, ready.map { it.index to it.seed })
            val progress = events.filterIsInstance<DiffusionEvent.Progress>().map { it.imageIndex to it.step }
            assertEquals((0..2).flatMap { image -> (0..6).map { image to it } }, progress)

            bridge.blockAtStep = 3
            val aborted = async { engine.generate(params.copy(count = 2)).toList() }
            withTimeout(10_000) { while (!(engine.isGenerating && bridge.isBlockedAtStep)) delay(1) }
            assertTrue(engine.abortActiveGeneration())
            assertIs<InferenceCancelledException>(assertIs<DiffusionEvent.Error>(aborted.await().last()).exception)
            bridge.blockAtStep = -1
        }
    }

    @Test
    fun aThrowingImageListenerAndBadBatchesAreTyped() = nativeTest {
        requireHooks()
        val real = createPlatformDiffusionBridge()
        withStub { ctx ->
            val delivered = mutableListOf<Int>()
            val listener = object : DiffusionProgressListener {
                override fun onProgress(phase: Int, step: Int, totalSteps: Int, secondsPerStep: Float, imageIndex: Int) = Unit

                override fun onImage(index: Int, seed: Long, width: Int, height: Int, pixels: ByteArray) {
                    delivered += index
                    error("image listener bug")
                }
            }
            val raw = params.toRaw()
            assertEquals(DiffusionStatus.CANCELLED, bridge.generate(ctx, raw.copy(count = 3), listener).status)
            assertEquals(listOf(0), delivered)
            KggmlDiffusionJni.nativeClearAbort(ctx)

            assertEquals(DiffusionStatus.INVALID_ARGUMENT, real.generate(ctx, raw.copy(count = 2), null).status)
            assertTrue("image_cb" in real.lastError(), real.lastError())
            val tooMany = real.generate(ctx, raw.copy(count = DiffusionGenerationParams.MAX_COUNT + 1), listener).status
            assertEquals(DiffusionStatus.INVALID_ARGUMENT, tooMany)
            assertTrue("batch_count" in real.lastError(), real.lastError())
        }
    }

    private companion object {
        const val LOAD_CLOSE_ITERATIONS = 5

        // KGGML_DIFFUSION_TEST_CONTROL_NET_* of kggml_diffusion_testing.h.
        const val CONTROL_NET_SD1 = 0
        const val CONTROL_NET_SD2 = 1
        const val CONTROL_NET_DIFFUSERS = 3
    }
}
