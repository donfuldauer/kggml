package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.llama.LlamaMultimodalBridge
import com.donfuldauer.kggml.llama.LlamaMultimodalCaps
import com.donfuldauer.kggml.llama.LlamaMultimodalChunksInfo
import com.donfuldauer.kggml.llama.LlamaMultimodalEval
import com.donfuldauer.kggml.llama.LlamaMultimodalHandle
import com.donfuldauer.kggml.llama.LlamaMultimodalImage
import com.donfuldauer.kggml.llama.LlamaMultimodalParams

/**
 * [LlamaMultimodalBridge] over JNI (Android, JVM desktop). Image bytes are passed by reference and copied natively for
 * [tokenize] only: no JNI critical region is held while libmtmd decodes or preprocesses them (#218).
 */
internal object JniMultimodalBridge : LlamaMultimodalBridge {
    override fun version(): String = KggmlLlamaMtmdJni.nativeVersion().orEmpty()

    override fun lastError(): String = KggmlLlamaMtmdJni.nativeLastError().orEmpty()

    override fun init(model: Long, projectorPath: String, params: LlamaMultimodalParams): LlamaMultimodalHandle {
        val ints = IntArray(KggmlLlamaMtmdJni.MTMD_PARAM_COUNT)
        ints[0] = params.backend
        ints[1] = params.threads
        ints[2] = params.flashAttention
        ints[3] = params.imageMinTokens
        ints[4] = params.imageMaxTokens
        ints[5] = params.warmup.toInt()
        return handle { KggmlLlamaMtmdJni.nativeMtmdInit(model, projectorPath.encodeToByteArray(), ints, it) }
    }

    override fun free(mtmd: Long): Unit = KggmlLlamaMtmdJni.nativeMtmdFree(mtmd)

    override fun caps(mtmd: Long): LlamaMultimodalCaps {
        val out = IntArray(KggmlLlamaMtmdJni.MTMD_CAPS_COUNT)
        val status = KggmlLlamaMtmdJni.nativeMtmdCaps(mtmd, out)
        return if (status != MTMD_STATUS_OK) LlamaMultimodalCaps(status) else LlamaMultimodalCaps(status, out[0] != 0, out[1] != 0, out[2])
    }

    override fun defaultMarker(): String = KggmlLlamaMtmdJni.nativeMtmdDefaultMarker() ?: "<__media__>"

    override fun tokenize(
        mtmd: Long,
        prompt: String,
        images: List<LlamaMultimodalImage>,
        addSpecial: Boolean,
        parseSpecial: Boolean,
    ): LlamaMultimodalHandle {
        val stride = KggmlLlamaMtmdJni.IMAGE_META_STRIDE
        val meta = IntArray(images.size * stride)
        images.forEachIndexed { i, image ->
            meta[i * stride] = image.format
            meta[i * stride + 1] = image.width
            meta[i * stride + 2] = image.height
        }
        val arrays = Array(images.size) { images[it].bytes }
        return handle {
            KggmlLlamaMtmdJni.nativeMtmdTokenize(
                mtmd,
                prompt.encodeToByteArray(),
                arrays,
                meta,
                addSpecial.toInt(),
                parseSpecial.toInt(),
                it,
            )
        }
    }

    override fun chunksFree(chunks: Long): Unit = KggmlLlamaMtmdJni.nativeMtmdChunksFree(chunks)

    override fun chunksInfo(chunks: Long): LlamaMultimodalChunksInfo {
        val out = IntArray(KggmlLlamaMtmdJni.CHUNKS_INFO_COUNT)
        val status = KggmlLlamaMtmdJni.nativeMtmdChunksInfo(chunks, out)
        return if (status !=
            MTMD_STATUS_OK
        ) {
            LlamaMultimodalChunksInfo(status)
        } else {
            LlamaMultimodalChunksInfo(status, out[0], out[1], out[2])
        }
    }

    override fun evalChunks(mtmd: Long, context: Long, chunks: Long, nPast: Int, seqId: Int, logitsLast: Boolean): LlamaMultimodalEval {
        val out = intArrayOf(nPast)
        val status = KggmlLlamaMtmdJni.nativeMtmdEvalChunks(mtmd, context, chunks, nPast, seqId, logitsLast.toInt(), out)
        return LlamaMultimodalEval(status, out[0])
    }

    override fun testLiveObjects(): Long = KggmlLlamaMtmdJni.nativeTestLiveObjects()

    /** Checks the loaded engine and returns this bridge (`kggml_llama_mtmd_check_engine`). */
    fun checked(): JniMultimodalBridge = apply { requireEngineMatch(KggmlLlamaMtmdJni.nativeCheckEngine(), ::lastError) }

    private inline fun handle(call: (LongArray) -> Int): LlamaMultimodalHandle {
        val out = LongArray(1)
        val status = call(out)
        return LlamaMultimodalHandle(status, if (status == MTMD_STATUS_OK) out[0] else 0L)
    }

    private fun Boolean.toInt(): Int = if (this) 1 else 0
}
