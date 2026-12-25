package com.donfuldauer.kggml.llama.multimodal

import com.donfuldauer.kggml.llama.LlamaMultimodalBridge
import com.donfuldauer.kggml.llama.LlamaMultimodalCaps
import com.donfuldauer.kggml.llama.LlamaMultimodalChunksInfo
import com.donfuldauer.kggml.llama.LlamaMultimodalEval
import com.donfuldauer.kggml.llama.LlamaMultimodalHandle
import com.donfuldauer.kggml.llama.LlamaMultimodalMedia
import com.donfuldauer.kggml.llama.LlamaMultimodalParams
import com.donfuldauer.kggml.llama.LlamaMultimodalPosition
import com.donfuldauer.kggml.llama.LlamaMultimodalVideo

/**
 * [LlamaMultimodalBridge] over JNI (Android, JVM desktop). Media arrays (image bytes, audio samples, video
 * frames) are passed by reference and copied natively for [tokenize] only: no JNI critical region is held while libmtmd
 * decodes, converts or preprocesses them (#218).
 */
internal object JniMultimodalBridge : LlamaMultimodalBridge {
    override fun version(): String = KggmlLlamaMtmdJni.nativeVersion().orEmpty()

    override fun lastError(): String = KggmlLlamaMtmdJni.nativeLastError().orEmpty()

    override fun init(model: Long, projectorPath: String, params: LlamaMultimodalParams): LlamaMultimodalHandle {
        // KggmlLlamaMtmdJni.MTMD_PARAM_COUNT values, in the order of kggml_llama_mtmd_params.
        val ints = with(params) { intArrayOf(backend, threads, flashAttention, imageMinTokens, imageMaxTokens, warmup.toInt()) }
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
        media: List<LlamaMultimodalMedia>,
        addSpecial: Boolean,
        parseSpecial: Boolean,
    ): LlamaMultimodalHandle {
        val stride = KggmlLlamaMtmdJni.MEDIA_META_STRIDE
        val meta = IntArray(media.size * stride)
        media.forEachIndexed { i, item ->
            // KggmlLlamaMtmdJni.MEDIA_META_STRIDE values per item, in this order (copyInto returns meta itself).
            val fps = (item.data as? LlamaMultimodalVideo)?.fps ?: 0f
            val _ = intArrayOf(item.kind, item.width, item.height, item.sampleRate, item.channels, fps.toRawBits())
                .copyInto(meta, i * stride)
        }
        val arrays = Array(media.size) { i ->
            val data = media[i].data
            if (data is LlamaMultimodalVideo) data.frames.toTypedArray() else data
        }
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

    override fun evalChunks(mtmd: Long, context: Long, chunks: Long, position: LlamaMultimodalPosition): LlamaMultimodalEval {
        val out = intArrayOf(position.nPast)
        val status = with(position) {
            KggmlLlamaMtmdJni.nativeMtmdEvalChunks(mtmd, context, chunks, nPast, seqId, logitsLast.toInt(), out)
        }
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
