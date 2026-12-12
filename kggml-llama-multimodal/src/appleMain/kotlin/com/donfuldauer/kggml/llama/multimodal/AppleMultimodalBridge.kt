package com.donfuldauer.kggml.llama.multimodal

import cnames.structs.kggml_llama_context
import cnames.structs.kggml_llama_model
import cnames.structs.kggml_llama_mtmd
import cnames.structs.kggml_llama_mtmd_chunks
import com.donfuldauer.kggml.llama.LlamaAddons
import com.donfuldauer.kggml.llama.LlamaMultimodalBridge
import com.donfuldauer.kggml.llama.LlamaMultimodalCaps
import com.donfuldauer.kggml.llama.LlamaMultimodalChunksInfo
import com.donfuldauer.kggml.llama.LlamaMultimodalEval
import com.donfuldauer.kggml.llama.LlamaMultimodalHandle
import com.donfuldauer.kggml.llama.LlamaMultimodalImage
import com.donfuldauer.kggml.llama.LlamaMultimodalParams
import com.donfuldauer.kggml.llama.LlamaMultimodalPosition
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_image
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_check_engine
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_chunks_free
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_chunks_info
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_default_marker
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_default_params
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_eval_chunks
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_free
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_get_caps
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_init
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_last_error
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_params
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tokenize
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_version
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.Pinned
import kotlinx.cinterop.UByteVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.convert
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.pin
import kotlinx.cinterop.ptr
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.toCPointer
import kotlinx.cinterop.toKString
import kotlinx.cinterop.toLong
import kotlinx.cinterop.value

/**
 * [LlamaMultimodalBridge] calling the `kggml_llama_mtmd.h` C ABI directly through Kotlin/Native cinterop. The add-on's
 * archive is linked statically with the app (nothing to load at run time). Image bytes are pinned
 * (`pin()`, zero-copy) for [tokenize] only; libmtmd copies or decodes them into the chunks.
 */
@OptIn(ExperimentalForeignApi::class)
internal object AppleMultimodalBridge : LlamaMultimodalBridge {
    override fun version(): String = kggml_llama_mtmd_version()?.toKString().orEmpty()

    override fun lastError(): String = kggml_llama_mtmd_last_error()?.toKString().orEmpty()

    override fun init(model: Long, projectorPath: String, params: LlamaMultimodalParams): LlamaMultimodalHandle = memScoped {
        val p = alloc<kggml_llama_mtmd_params>()
        val defaults = kggml_llama_mtmd_default_params(p.ptr).toInt()
        if (defaults != MTMD_STATUS_OK) return@memScoped LlamaMultimodalHandle(defaults)
        p.backend = params.backend
        p.n_threads = params.threads
        p.flash_attn = params.flashAttention
        p.image_min_tokens = params.imageMinTokens
        p.image_max_tokens = params.imageMaxTokens
        p.warmup = params.warmup.toInt()
        val out = alloc<CPointerVar<kggml_llama_mtmd>>()
        val status = kggml_llama_mtmd_init(modelPtr(model), projectorPath, p.ptr, out.ptr).toInt()
        LlamaMultimodalHandle(status, if (status == MTMD_STATUS_OK) out.value.toLong() else 0L)
    }

    override fun free(mtmd: Long): Unit = kggml_llama_mtmd_free(mtmdPtr(mtmd))

    override fun caps(mtmd: Long): LlamaMultimodalCaps = memScoped {
        val vision = alloc<IntVar>()
        val audio = alloc<IntVar>()
        val rate = alloc<IntVar>()
        val status = kggml_llama_mtmd_get_caps(mtmdPtr(mtmd), vision.ptr, audio.ptr, rate.ptr).toInt()
        if (status != MTMD_STATUS_OK) {
            LlamaMultimodalCaps(status)
        } else {
            LlamaMultimodalCaps(status, vision.value != 0, audio.value != 0, rate.value)
        }
    }

    override fun defaultMarker(): String = kggml_llama_mtmd_default_marker()?.toKString() ?: "<__media__>"

    override fun tokenize(
        mtmd: Long,
        prompt: String,
        images: List<LlamaMultimodalImage>,
        addSpecial: Boolean,
        parseSpecial: Boolean,
    ): LlamaMultimodalHandle {
        // Every image is pinned (zero-copy) for this call only; libmtmd copies / decodes it into the chunks.
        val pins = ArrayList<Pinned<ByteArray>?>(images.size)
        try {
            for (image in images) pins += if (image.bytes.isEmpty()) null else image.bytes.pin()
            return memScoped {
                val descs = if (images.isEmpty()) null else allocArray<kggml_llama_image>(images.size)
                images.forEachIndexed { i, image ->
                    val d = descs!![i]
                    d.data = pins[i]?.addressOf(0)?.reinterpret<UByteVar>()
                    d.size = image.bytes.size.convert()
                    d.format = image.format
                    d.width = image.width.coerceAtLeast(0).toUInt()
                    d.height = image.height.coerceAtLeast(0).toUInt()
                }
                val out = alloc<CPointerVar<kggml_llama_mtmd_chunks>>()
                val status = kggml_llama_mtmd_tokenize(
                    mtmdPtr(mtmd),
                    prompt,
                    descs,
                    images.size,
                    addSpecial.toInt(),
                    parseSpecial.toInt(),
                    out.ptr,
                ).toInt()
                LlamaMultimodalHandle(status, if (status == MTMD_STATUS_OK) out.value.toLong() else 0L)
            }
        } finally {
            pins.forEach { it?.unpin() }
        }
    }

    override fun chunksFree(chunks: Long): Unit = kggml_llama_mtmd_chunks_free(chunksPtr(chunks))

    override fun chunksInfo(chunks: Long): LlamaMultimodalChunksInfo = memScoped {
        val tokens = alloc<IntVar>()
        val positions = alloc<IntVar>()
        val count = alloc<IntVar>()
        val status = kggml_llama_mtmd_chunks_info(chunksPtr(chunks), tokens.ptr, positions.ptr, count.ptr).toInt()
        if (status != MTMD_STATUS_OK) {
            LlamaMultimodalChunksInfo(status)
        } else {
            LlamaMultimodalChunksInfo(status, tokens.value, positions.value, count.value)
        }
    }

    override fun evalChunks(mtmd: Long, context: Long, chunks: Long, position: LlamaMultimodalPosition): LlamaMultimodalEval =
        memScoped {
            val next = alloc<IntVar>()
            next.value = position.nPast
            val status = kggml_llama_mtmd_eval_chunks(
                mtmdPtr(mtmd),
                contextPtr(context),
                chunksPtr(chunks),
                position.nPast,
                position.seqId,
                position.logitsLast.toInt(),
                next.ptr,
            ).toInt()
            LlamaMultimodalEval(status, next.value)
        }

    /** Checks the linked engine (`kggml_llama_mtmd_check_engine`) and returns this bridge. */
    fun checked(): AppleMultimodalBridge = apply { requireEngineMatch(kggml_llama_mtmd_check_engine().toInt(), ::lastError) }

    private fun modelPtr(handle: Long): CPointer<kggml_llama_model>? = handle.toCPointer()

    private fun contextPtr(handle: Long): CPointer<kggml_llama_context>? = handle.toCPointer()

    private fun mtmdPtr(handle: Long): CPointer<kggml_llama_mtmd>? = handle.toCPointer()

    private fun chunksPtr(handle: Long): CPointer<kggml_llama_mtmd_chunks>? = handle.toCPointer()

    private fun Boolean.toInt(): Int = if (this) 1 else 0
}

/** The archive is linked statically: nothing to load, only the engine check (after the engine's bridge exists). */
internal actual fun createPlatformMultimodalBridge(): LlamaMultimodalBridge {
    LlamaAddons.loadEngine()
    return AppleMultimodalBridge.checked()
}
