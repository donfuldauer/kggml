package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.runtime.BackendDiagnostics
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.ConcurrentSet
import com.donfuldauer.kggml.testing.FakeBackendDiagnostics
import com.donfuldauer.kggml.testing.NativeWorkGate
import com.donfuldauer.kggml.testing.update
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.plusAssign

/** Opens a [DiffusionEngine] on [bridge]: the common entry point of the engine tests. */
internal suspend fun openTestEngine(
    bridge: NativeDiffusionBridge,
    config: BackendConfig = BackendConfig.CPU,
    available: Set<ComputeBackend> = setOf(ComputeBackend.CPU_ONLY),
    options: DiffusionEngineOptions = DiffusionEngineOptions(),
    model: DiffusionModelFiles = DiffusionModelFiles(modelPath = "/models/sd15.gguf"),
    dispatcherFactory: SerialDispatcherFactory = SerialDispatcherFactory.Default,
    autoExcluded: Set<ComputeBackend> = emptySet(),
    diagnostics: BackendDiagnostics = FakeBackendDiagnostics(),
): DiffusionEngine = DiffusionEngine.open(
    model,
    config,
    options,
    DiffusionBridgeHolder { bridge },
    { available },
    dispatcherFactory,
    autoExcluded,
    diagnostics,
)

internal data class GenerateCall(val context: Long, val params: RawGenerateParams, val hadListener: Boolean)

/**
 * Deterministic in-memory stand-in for the `kggml_diffusion.h` ABI.
 *
 * - [contextCreate] returns [createStatus] for the requested backend kind (default OK) and tracks the handle.
 * - [generate] behaves like the native wrapper: a latched abort cancels before any work; then it reports `0..steps`
 *   to the listener, calls [onStep] after each point (tests may block there, e.g. until an abort is requested) and
 *   stops with CANCELLED at the first point after an abort was latched. With a live-preview request
 *   ([RawGenerateParams.previewMode], #410) each denoising step that is a multiple of the interval first hands
 *   [previewPixels] to the listener's `onPreview`, like the native dispatch. On success it "allocates" a native image,
 *   copies a deterministic gradient out of it and "frees" it, so tests can assert that no image buffer leaks. A batch
 *   ([RawGenerateParams.count], #422) samples every image, then decodes each and hands it to the listener's `onImage`
 *   ([deliveredImages] of them), its gradient made with `seed + index`. With a step cache ([RawGenerateParams.cache], #423)
 *   half of the steps of each image count as cached.
 * - Every handle is tracked so tests can assert that each context is freed exactly once.
 */
internal class FakeDiffusionBridge(
    /** Status returned by contextCreate per requested backend kind. */
    val createStatus: (backendKind: Int) -> Int = { DiffusionStatus.OK },
    /** The [lastError] text a failed create leaves (the native layer's message). */
    val createError: (backendKind: Int) -> String = { "create failed for backend $it" },
    /** Effective backend reported by contextInfo (`null` = the requested one). */
    var reportedBackend: Int? = null,
    var supportsImageGeneration: Boolean = true,
    /** Invoked inside generate after each progress point (may block or request an abort). */
    var onStep: (FakeDiffusionBridge, Long, Int) -> Unit = { _, _, _ -> },
    /** Forced status of generate after the steps ran (e.g. NATIVE_FAILURE / OUT_OF_MEMORY). */
    var generateStatus: Int = DiffusionStatus.OK,
    /** The [lastError] text a forced [generateStatus] leaves. */
    var generateError: String = "forced failure",
    /** Overrides the produced image dimensions (to simulate a misbehaving native layer). */
    var imageDims: ((RawGenerateParams) -> Triple<Int, Int, Int>)? = null,
    /** Extra progress points reported after the denoising steps (simulated VAE tiles), `0..vaeTiles`. */
    var vaeTiles: Int = 0,
    /** `spatial_multiple` reported by contextInfo (8, like the native test stub; 64 = an SD 1.x / 2.x / XL model). */
    var spatialMultiple: Int = 8,
    /**
     * Progress points reported before the denoising steps of an image-to-image request (simulated VAE encode tiles,
     * [DiffusionNativePhase.VAE_ENCODE]), `0..encodeTiles`.
     */
    var encodeTiles: Int = 0,
    /** How many images of a batch reach the listener (`null` = all; fewer simulates a misbehaving native layer). */
    var deliveredImages: Int? = null,
    /** `cache_modes` reported by contextInfo (default: a UNet model, #423). */
    var cacheModes: Int = (1 shl DiffusionCacheMode.UCACHE.nativeValue) or (1 shl DiffusionCacheMode.SPECTRUM.nativeValue),
) : NativeDiffusionBridge {
    private val nextHandle = AtomicInt(1000)
    private val liveRef = ConcurrentSet<Long>()
    private val aborts = ConcurrentSet<Long>()
    private val backendOf = AtomicReference<Map<Long, Int>>(emptyMap())
    private val encoderOf = AtomicReference<Map<Long, Boolean>>(emptyMap())

    val creates = ConcurrentLog<RawContextParams>()
    val generates = ConcurrentLog<GenerateCall>()
    val frees = ConcurrentLog<Long>()
    val clears = AtomicInt(0)
    val imagesAllocated = AtomicInt(0)
    val imagesFreed = AtomicInt(0)
    val cancelledAtStep = ConcurrentLog<Int>()
    var lastErrorText = ""

    /** Every progress point of a generation passes through it (call counts, blocking until aborted). */
    val gate = NativeWorkGate()

    val live: Set<Long> get() = liveRef.items

    override fun moduleVersion(): String = "1.0.0"

    override fun upstreamVersion(): String = "fake-sd"

    override fun upstreamCommit(): String = "0".repeat(40)

    override fun systemInfo(): String = "fake"

    override fun statusName(status: Int): String = "KGGML_STATUS_$status"

    override fun lastError(): String = lastErrorText

    override fun contextCreate(params: RawContextParams): RawHandleResult {
        creates.add(params)
        val status = createStatus(params.backend)
        if (status != DiffusionStatus.OK) {
            lastErrorText = createError(params.backend)
            return RawHandleResult(status, 0L)
        }
        val handle = nextHandle.addAndFetch(1).toLong()
        backendOf.update { it + (handle to params.backend) }
        encoderOf.update { it + (handle to !params.vaeDecodeOnly) }
        liveRef.add(handle)
        return RawHandleResult(DiffusionStatus.OK, handle)
    }

    override fun contextFree(context: Long) {
        frees.add(context)
        check(context in live) { "double free / unknown context $context" }
        liveRef.remove(context)
        aborts.remove(context)
    }

    override fun contextInfo(context: Long): RawContextInfo {
        check(context in live) { "contextInfo on dead context $context" }
        val backend = reportedBackend ?: backendOf.load().getValue(context)
        return RawContextInfo(
            status = DiffusionStatus.OK,
            backend = backend,
            usesGpu = backend != DiffusionBackendKind.CPU,
            threads = 4,
            supportsImageGeneration = supportsImageGeneration,
            defaultSampleMethod = DiffusionSampler.EULER_A.nativeValue,
            spatialMultiple = spatialMultiple,
            vaeEncoder = encoderOf.load().getValue(context),
            cacheModes = cacheModes,
        )
    }

    override fun requestAbort(context: Long) = aborts.add(context)

    /** Invoked on the engine thread inside every `clearAbort` (e.g. to hold it right before the abort is armed). */
    var onClearAbort: () -> Unit = {}

    override fun clearAbort(context: Long) {
        clears += 1
        aborts.remove(context)
        onClearAbort()
    }

    override fun abortRequested(context: Long): Boolean = context in aborts

    /** Addresses passed to [registerVocab], in order. */
    val registeredVocabAddresses: MutableList<Long> = mutableListOf()

    /** Kinds [vocabRegistered] reports as registered. */
    val registeredVocabKinds: MutableSet<Int> = mutableSetOf()

    /** Status [registerVocab] returns. */
    var registerVocabStatus: Int = DiffusionStatus.OK

    override fun registerVocab(address: Long): Int {
        registeredVocabAddresses += address
        return registerVocabStatus
    }

    override fun vocabRegistered(kind: Int): Boolean = kind in registeredVocabKinds

    val cannyCalls = ConcurrentLog<RawCannyParams>()

    /** Status [cannyEdges] returns. */
    var cannyStatus: Int = DiffusionStatus.OK

    /** Inverts the pixels: enough to tell the output from the input. */
    override fun cannyEdges(image: RawImageInput, params: RawCannyParams, out: ByteArray): Int {
        cannyCalls.add(params)
        if (cannyStatus == DiffusionStatus.OK) image.pixels.forEachIndexed { i, value -> out[i] = (255 - value).toByte() }
        return cannyStatus
    }

    override fun generate(context: Long, params: RawGenerateParams, listener: DiffusionProgressListener?): RawImageResult {
        check(context in live) { "generate on dead context $context" }
        generates.add(GenerateCall(context, params, listener != null))
        if (abortRequested(context)) {
            lastErrorText = "an abort is latched on this context"
            cancelledAtStep.add(-1)
            return RawImageResult(DiffusionStatus.CANCELLED)
        }
        return gate.run({ abortRequested(context) }) { render(context, params, listener) }
    }

    private fun render(context: Long, params: RawGenerateParams, listener: DiffusionProgressListener?): RawImageResult {
        fun phase(total: Int, nativePhase: Int = DiffusionNativePhase.DENOISING, image: Int = 0): Boolean {
            for (step in 0..total) {
                val previewDue = nativePhase == DiffusionNativePhase.DENOISING && step > 0 &&
                    params.previewMode != RawGenerateParams.PREVIEW_NONE && step % params.previewInterval == 0
                if (previewDue) {
                    listener?.onPreview(step, total, params.width, params.height, previewPixels(params.width, params.height, step), image)
                }
                listener?.onProgress(nativePhase, step, total, 0.25f, image)
                onStep(this, context, step)
                if (abortRequested(context)) {
                    lastErrorText = "generation aborted at progress step $step/$total"
                    cancelledAtStep.add(step)
                    return false
                }
            }
            return true
        }
        if (params.initImage != null && !encoderOf.load().getValue(context)) {
            lastErrorText = "init_image needs a context created with vae_decode_only = 0"
            return RawImageResult(DiffusionStatus.INVALID_ARGUMENT)
        }
        if (params.initImage != null && encodeTiles > 0 && !phase(encodeTiles, DiffusionNativePhase.VAE_ENCODE)) {
            return RawImageResult(DiffusionStatus.CANCELLED)
        }
        for (image in 0 until params.count) {
            if (!phase(params.sampleSteps, image = image)) return RawImageResult(DiffusionStatus.CANCELLED)
        }
        if (params.count > 1) {
            return renderBatch(params, listener) { image ->
                vaeTiles == 0 || phase(vaeTiles, DiffusionNativePhase.VAE_DECODE, image)
            }
        }
        if (vaeTiles > 0 && !phase(vaeTiles, DiffusionNativePhase.VAE_DECODE)) return RawImageResult(DiffusionStatus.CANCELLED)
        if (generateStatus != DiffusionStatus.OK) {
            lastErrorText = generateError
            return RawImageResult(generateStatus)
        }
        val (w, h, c) = imageDims?.invoke(params) ?: Triple(params.width, params.height, 3)
        imagesAllocated += 1
        try {
            return RawImageResult(DiffusionStatus.OK, w, h, c, gradient(w, h, c, params.seed), cachedSteps(params))
        } finally {
            imagesFreed += 1 // kggml_diffusion_image_free()
        }
    }

    /** Decodes the images of a batch one by one; a listener that throws latches an abort, like in the real bridges. */
    private fun renderBatch(params: RawGenerateParams, listener: DiffusionProgressListener?, decode: (Int) -> Boolean): RawImageResult {
        for (image in 0 until (deliveredImages ?: params.count)) {
            if (!decode(image)) return RawImageResult(DiffusionStatus.CANCELLED)
            val (w, h, c) = imageDims?.invoke(params) ?: Triple(params.width, params.height, 3)
            val seed = params.seed + image
            imagesAllocated += 1
            try {
                listener?.onImage(image, seed, w, h, gradient(w, h, c, seed))
            } catch (_: RuntimeException) {
                return RawImageResult(DiffusionStatus.CANCELLED)
            } finally {
                imagesFreed += 1
            }
        }
        if (generateStatus != DiffusionStatus.OK) lastErrorText = generateError
        return RawImageResult(generateStatus, cachedSteps = cachedSteps(params))
    }

    private fun cachedSteps(params: RawGenerateParams): Int = if (params.cache == null) 0 else params.sampleSteps / 2 * params.count

    companion object {
        /** Every pixel of the fake preview of [step] is {step, step, step}. */
        fun previewPixels(width: Int, height: Int, step: Int): ByteArray = ByteArray(width * height * 3) { step.toByte() }

        /** Pixel (x, y) channel k = (x + 3y + 7k + seed) & 255. */
        fun gradient(width: Int, height: Int, channels: Int, seed: Long): ByteArray {
            val out = ByteArray(maxOf(0, width * height * channels))
            var i = 0
            for (y in 0 until height) {
                for (x in 0 until width) {
                    for (k in 0 until channels) {
                        out[i++] = ((x + 3 * y + 7 * k + seed.toInt()) and 255).toByte()
                    }
                }
            }
            return out
        }
    }
}
