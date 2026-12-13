package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InternalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.runtime.BackendFallbackTracker
import kotlin.concurrent.atomics.AtomicReference

/**
 * The native interface of the multimodal add-on `kggml-llama-multimodal` (#450): a 1:1 view of its C ABI
 * (`kggml_llama_mtmd.h`, libmtmd), implemented by the add-on's JNI and cinterop bridges and registered with
 * [LlamaAddons.registerMultimodal] by `LlamaMultimodal.install()`. [LlamaEngine] calls it for projectors and image
 * prompts; without it a projector fails with an [InvalidInputException] that names the add-on.
 *
 * Handles are the engine's `kggml_llama_model` / `kggml_llama_context` pointers and the add-on's projector / chunks
 * pointers, as `Long`. Every call happens on the owning engine's serial dispatcher; [lastError] must be read on the same
 * thread right after the failing call. Not public API: it changes with the add-on, which is always the same Kggml
 * version as the engine (the bridges check it when the add-on is installed).
 */
@InternalKggmlApi
public interface LlamaMultimodalBridge {
    /** `kggml_llama_mtmd_version()`: the add-on's Kggml version. */
    public fun version(): String

    /** `kggml_llama_mtmd_last_error()`: the calling thread's last add-on error. */
    public fun lastError(): String

    /** `kggml_llama_mtmd_init()`: loads the projector at [projectorPath] for [model]. */
    public fun init(model: Long, projectorPath: String, params: LlamaMultimodalParams): LlamaMultimodalHandle

    /** `kggml_llama_mtmd_free()`. */
    public fun free(mtmd: Long)

    /** `kggml_llama_mtmd_get_caps()`. */
    public fun caps(mtmd: Long): LlamaMultimodalCaps

    /** `kggml_llama_mtmd_default_marker()`: the media marker that stands for one image (`"<__media__>"`). */
    public fun defaultMarker(): String

    /** `kggml_llama_mtmd_tokenize()`: splits [prompt] at its markers and preprocesses [images] in memory. */
    public fun tokenize(
        mtmd: Long,
        prompt: String,
        images: List<LlamaMultimodalImage>,
        addSpecial: Boolean,
        parseSpecial: Boolean,
    ): LlamaMultimodalHandle

    /** `kggml_llama_mtmd_chunks_free()`. */
    public fun chunksFree(chunks: Long)

    /** `kggml_llama_mtmd_chunks_info()`. */
    public fun chunksInfo(chunks: Long): LlamaMultimodalChunksInfo

    /** `kggml_llama_mtmd_eval_chunks()`: encodes and evaluates [chunks] into [context] at [position]. */
    public fun evalChunks(mtmd: Long, context: Long, chunks: Long, position: LlamaMultimodalPosition): LlamaMultimodalEval

    /** Test hook: the add-on's live projectors and chunks, or -1 when its library has no test hooks (release builds). */
    public fun testLiveObjects(): Long = -1L
}

/**
 * `kggml_llama_mtmd_params`.
 *
 * @property backend the `kggml_backend_kind` of the encoder.
 * @property threads CPU threads (0: the runtime's default).
 * @property flashAttention -1 auto, 0 off, 1 on.
 * @property imageMinTokens minimum tokens per image (0: from the projector).
 * @property imageMaxTokens maximum tokens per image (0: from the projector).
 * @property warmup whether to run a warm-up encode at load.
 */
@InternalKggmlApi
public class LlamaMultimodalParams(
    public val backend: Int,
    public val threads: Int,
    public val flashAttention: Int,
    public val imageMinTokens: Int,
    public val imageMaxTokens: Int,
    public val warmup: Boolean,
)

/**
 * A status and, when it is OK, a native handle (a projector or tokenized chunks).
 *
 * @property status the `kggml_status`.
 * @property handle the handle, 0 on failure.
 */
@InternalKggmlApi
public class LlamaMultimodalHandle(public val status: Int, public val handle: Long = 0L)

/**
 * `kggml_llama_mtmd_get_caps()`.
 *
 * @property status the `kggml_status`.
 * @property vision whether the projector accepts images.
 * @property audio whether it accepts audio.
 * @property audioSampleRate the audio sample rate, -1 without audio.
 */
@InternalKggmlApi
public class LlamaMultimodalCaps(
    public val status: Int,
    public val vision: Boolean = false,
    public val audio: Boolean = false,
    public val audioSampleRate: Int = -1,
)

/**
 * `kggml_llama_mtmd_chunks_info()`.
 *
 * @property status the `kggml_status`.
 * @property tokens text tokens plus image embeddings.
 * @property positions KV-cache positions the chunks occupy.
 * @property images the number of images.
 */
@InternalKggmlApi
public class LlamaMultimodalChunksInfo(
    public val status: Int,
    public val tokens: Int = 0,
    public val positions: Int = 0,
    public val images: Int = 0,
)

/**
 * Where `kggml_llama_mtmd_eval_chunks()` evaluates.
 *
 * @property nPast the first KV-cache position.
 * @property seqId the sequence.
 * @property logitsLast whether the logits of the last token are computed.
 */
@InternalKggmlApi
public class LlamaMultimodalPosition(public val nPast: Int, public val seqId: Int, public val logitsLast: Boolean)

/**
 * `kggml_llama_mtmd_eval_chunks()`.
 *
 * @property status the `kggml_status`.
 * @property nextPosition the position after the evaluated chunks (also set on failure).
 */
@InternalKggmlApi
public class LlamaMultimodalEval(public val status: Int, public val nextPosition: Int)

/**
 * `kggml_llama_image`: [bytes] are read in place by the bridges (pinned or copied natively only for the call).
 *
 * @property format [FORMAT_RGB] or [FORMAT_ENCODED].
 * @property width pixels per row ([FORMAT_RGB] only).
 * @property height rows ([FORMAT_RGB] only).
 * @property bytes packed RGB888 pixels, or the encoded file.
 */
@InternalKggmlApi
public class LlamaMultimodalImage(public val format: Int, public val width: Int, public val height: Int, public val bytes: ByteArray) {
    /**
     * `KGGML_LLAMA_IMAGE_*`. Annotated on its own: the JVM ABI dump lists the companion as a separate class, which the
     * class-level annotation does not filter out.
     */
    @InternalKggmlApi
    public companion object {
        /** Raw packed RGB888 (`KGGML_LLAMA_IMAGE_RGB`). */
        public const val FORMAT_RGB: Int = 0

        /** PNG / JPEG / BMP / GIF / ... bytes (`KGGML_LLAMA_IMAGE_ENCODED`). */
        public const val FORMAT_ENCODED: Int = 1
    }
}

/**
 * The add-ons installed into `kggml-llama` (#450). An add-on registers itself here when the app calls its `install()`;
 * registration is idempotent and thread-safe (the first registration wins), with no reflection or `ServiceLoader`, so it
 * works the same on every platform. Not public API: apps call the add-on's `install()`.
 */
@InternalKggmlApi
public object LlamaAddons {
    /** Maven coordinate of the multimodal add-on, named in the error of a projector used without it. */
    public const val MULTIMODAL_COORDINATE: String = "com.donfuldauer:kggml-llama-multimodal"

    private val multimodalBridge = AtomicReference<LlamaMultimodalBridge?>(null)

    /** The multimodal add-on's bridge, or `null` when it is not installed. */
    public val multimodal: LlamaMultimodalBridge? get() = multimodalBridge.load()

    /** Registers the multimodal add-on's [bridge]; returns `true` when this call registered it (a no-op otherwise). */
    @IgnorableReturnValue
    public fun registerMultimodal(bridge: LlamaMultimodalBridge): Boolean = multimodalBridge.compareAndSet(null, bridge)

    /**
     * Loads `kggml-llama`'s native libraries (and the shared runtime) when they are not loaded yet: an add-on's native
     * library links the engine's, so the add-on calls this before loading its own.
     *
     * @throws com.donfuldauer.kggml.core.NativeFailureException if they cannot be loaded.
     */
    public fun loadEngine() {
        val _ = LlamaBridgeHolder.platform.get() // loads on first use; the bridge itself is not needed here
    }

    /** The error of a projector, or an image prompt, without the multimodal add-on. */
    internal fun multimodalMissing(): InvalidInputException = InvalidInputException(
        "images and LlamaEngineOptions.projectorPath need the multimodal add-on: add $MULTIMODAL_COORDINATE and call " +
            "LlamaMultimodal.install() before creating the engine",
    )
}

/**
 * Loads the libmtmd projector at [path] for [model] with [params] (on their backend); returns whether it accepts images, or `null` when the
 * engine may fall back ([fallback] is not `null`) and the load reports `BACKEND_UNAVAILABLE` (the GPU refused the
 * projector weights, #276). [adopt] receives the projector handle as soon as it exists, so the engine frees it when a
 * later step fails.
 */
internal fun NativeLlamaBridge.loadProjector(
    model: Long,
    path: String,
    params: RawMtmdParams,
    fallback: BackendFallbackTracker?,
    adopt: (Long) -> Unit,
): Boolean? {
    val backend = requireNotNull(LlamaBackendKind.toComputeBackend(params.backend)) { "unknown backend kind ${params.backend}" }
    val created = mtmdInit(model, path, params)
    if (created.status == LlamaStatus.BACKEND_UNAVAILABLE && fallback != null) {
        fallback.failed(backend, ::mtmdLastError) // the thread-local message of the refused projector
        return null
    }
    check(created.status, "kggml_llama_mtmd_init", backend)
    adopt(created.handle)
    val caps = mtmdCaps(created.handle)
    check(caps.status, "kggml_llama_mtmd_get_caps", backend)
    return caps.vision
}
