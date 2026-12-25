package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InternalKggmlApi
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.runtime.BackendFallbackTracker
import kotlin.concurrent.atomics.AtomicReference

/**
 * The native interface of the multimodal add-on `kggml-llama-multimodal` (#450): a 1:1 view of its C ABI
 * (`kggml_llama_mtmd.h`, libmtmd), implemented by the add-on's JNI and cinterop bridges and registered with
 * [LlamaAddons.registerMultimodal] by `LlamaMultimodal.install()`. [LlamaEngine] calls it for projectors and media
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

    /** `kggml_llama_mtmd_default_marker()`: the media marker that stands for one media item (`"<__media__>"`). */
    public fun defaultMarker(): String

    /**
     * `kggml_llama_mtmd_tokenize_media()`: splits [prompt] at its markers and preprocesses [media] (images, audio,
     * video) in memory.
     */
    public fun tokenize(
        mtmd: Long,
        prompt: String,
        media: List<LlamaMultimodalMedia>,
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
 * @property audio whether it accepts audio in regular prompts (an audio encoder that is not stream-only or speech output).
 * @property audioSampleRate the audio encoder's sample rate, -1 without one.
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
 * @property tokens text tokens plus media embeddings.
 * @property positions KV-cache positions the chunks occupy.
 * @property media the number of media items (images, clips and videos).
 */
@InternalKggmlApi
public class LlamaMultimodalChunksInfo(
    public val status: Int,
    public val tokens: Int = 0,
    public val positions: Int = 0,
    public val media: Int = 0,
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
 * `kggml_llama_media`: [data] is read in place by the bridges (pinned or copied natively only for the call).
 *
 * @property kind one of the `KIND_*` constants.
 * @property width pixels per row ([KIND_IMAGE_RGB] and [KIND_VIDEO_RGB] only).
 * @property height rows ([KIND_IMAGE_RGB] and [KIND_VIDEO_RGB] only).
 * @property sampleRate samples per second ([KIND_AUDIO_PCM_F32] / [KIND_AUDIO_PCM_S16] only).
 * @property channels interleaved channels ([KIND_AUDIO_PCM_F32] / [KIND_AUDIO_PCM_S16] only).
 * @property data a `ByteArray` (images, encoded audio), a `FloatArray` ([KIND_AUDIO_PCM_F32]), a `ShortArray`
 *   ([KIND_AUDIO_PCM_S16]) or a [LlamaMultimodalVideo] ([KIND_VIDEO_RGB]).
 */
@InternalKggmlApi
public class LlamaMultimodalMedia(
    public val kind: Int,
    public val width: Int,
    public val height: Int,
    public val sampleRate: Int,
    public val channels: Int,
    public val data: Any,
) {
    /**
     * `KGGML_LLAMA_MEDIA_*`. Annotated on its own: the JVM ABI dump lists the companion as a separate class, which the
     * class-level annotation does not filter out.
     */
    @InternalKggmlApi
    public companion object {
        /** Raw packed RGB888 (`KGGML_LLAMA_MEDIA_IMAGE_RGB`). */
        public const val KIND_IMAGE_RGB: Int = 0

        /** PNG / JPEG / BMP / GIF / ... bytes (`KGGML_LLAMA_MEDIA_IMAGE_ENCODED`). */
        public const val KIND_IMAGE_ENCODED: Int = 1

        /** Interleaved float PCM (`KGGML_LLAMA_MEDIA_AUDIO_PCM_F32`). */
        public const val KIND_AUDIO_PCM_F32: Int = 2

        /** Interleaved signed 16-bit PCM (`KGGML_LLAMA_MEDIA_AUDIO_PCM_S16`). */
        public const val KIND_AUDIO_PCM_S16: Int = 3

        /** WAV / MP3 / FLAC bytes (`KGGML_LLAMA_MEDIA_AUDIO_ENCODED`). */
        public const val KIND_AUDIO_ENCODED: Int = 4

        /** The raw RGB888 frames of one video (`KGGML_LLAMA_MEDIA_VIDEO_RGB`). */
        public const val KIND_VIDEO_RGB: Int = 5
    }
}

/**
 * `kggml_llama_video`: the data of a [LlamaMultimodalMedia.KIND_VIDEO_RGB] item.
 *
 * @property frames the packed RGB888 pixels of each frame, all of the same size.
 * @property fps frames per second.
 */
@InternalKggmlApi
public class LlamaMultimodalVideo(public val frames: List<ByteArray>, public val fps: Float) {
    init {
        // The bridges pass one frame size for all of them.
        require(frames.all { it.size == frames.first().size }) { "all frames must have the same size" }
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
    private val agentBridge = AtomicReference<LlamaAgentBridge?>(null)

    /** The multimodal add-on's bridge, or `null` when it is not installed. */
    public val multimodal: LlamaMultimodalBridge? get() = multimodalBridge.load()

    /** Registers the multimodal add-on's [bridge]; returns `true` when this call registered it (a no-op otherwise). */
    @IgnorableReturnValue
    public fun registerMultimodal(bridge: LlamaMultimodalBridge): Boolean = multimodalBridge.compareAndSet(null, bridge)

    /** Maven coordinate of the agent add-on, named in the error of reply parsing without it (#407). */
    public const val AGENT_COORDINATE: String = "com.donfuldauer:kggml-llama-agent"

    /** The agent add-on's bridge, or `null` when it is not installed. */
    public val agent: LlamaAgentBridge? get() = agentBridge.load()

    /** Registers the agent add-on's [bridge]; returns `true` when this call registered it (a no-op otherwise). */
    @IgnorableReturnValue
    public fun registerAgent(bridge: LlamaAgentBridge): Boolean = agentBridge.compareAndSet(null, bridge)

    /**
     * Loads `kggml-llama`'s native libraries (and the shared runtime) when they are not loaded yet: an add-on's native
     * library links the engine's, so the add-on calls this before loading its own.
     *
     * @throws com.donfuldauer.kggml.core.NativeFailureException if they cannot be loaded.
     */
    public fun loadEngine() {
        val _ = LlamaBridgeHolder.platform.get() // loads on first use; the bridge itself is not needed here
    }

    /** The error of [ChatReasoning.PARSE] / [ChatReasoning.HIDE] without the agent add-on. */
    internal fun agentMissing(): InvalidInputException = InvalidInputException(
        "ChatOptions.reasoning PARSE and HIDE need the agent add-on: add $AGENT_COORDINATE and call LlamaAgent.install() " +
            "before chatting, or use ChatReasoning.RAW",
    )

    /** The error of a projector, or a media prompt, without the multimodal add-on. */
    internal fun multimodalMissing(): InvalidInputException = InvalidInputException(
        "images, audio, video and LlamaEngineOptions.projectorPath need the multimodal add-on: " +
            "add $MULTIMODAL_COORDINATE and call " +
            "LlamaMultimodal.install() before creating the engine",
    )
}

/**
 * Loads the libmtmd projector at [path] for [model] with [params] (on their backend); returns its capabilities, or `null` when the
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
): RawMtmdCaps? {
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
    return caps
}
