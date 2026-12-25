package com.donfuldauer.kggml.llama.multimodal

/**
 * [NativeSpeechBridge] over JNI (Android, JVM desktop). A speaker clip is copied natively (`GetFloatArrayRegion`), never
 * pinned, and every audio chunk comes back as a new `FloatArray` (#218).
 */
internal object JniSpeechBridge : NativeSpeechBridge {
    override fun lastError(): String = KggmlLlamaMtmdJni.nativeLastError().orEmpty()

    override fun load(params: RawSpeechParams): RawSpeechHandle {
        // KggmlLlamaMtmdJni.TTS_PARAM_COUNT values, in the order of kggml_llama_mtmd_tts_params.
        val ints = with(params) { intArrayOf(backend, gpuLayers, threads, flashAttention, if (useMmap) 1 else 0) }
        val out = LongArray(1)
        val status = KggmlLlamaMtmdJni.nativeTtsLoad(
            params.modelPath.encodeToByteArray(),
            params.projectorPath.encodeToByteArray(),
            ints,
            out,
        )
        return RawSpeechHandle(status, out[0])
    }

    override fun free(tts: Long): Unit = KggmlLlamaMtmdJni.nativeTtsFree(tts)

    override fun info(tts: Long): RawSpeechInfo {
        val out = IntArray(KggmlLlamaMtmdJni.TTS_INFO_COUNT)
        val status = KggmlLlamaMtmdJni.nativeTtsInfo(tts, out)
        if (status != MTMD_STATUS_OK) return RawSpeechInfo(status)
        val voices = List(out[1]) { KggmlLlamaMtmdJni.nativeTtsVoiceName(tts, it)?.decodeToString().orEmpty() }
        return RawSpeechInfo(status, out[0], voices, out[2] != 0)
    }

    override fun begin(tts: Long, text: String, options: RawSpeechOptions): Int = KggmlLlamaMtmdJni.nativeTtsBegin(
        tts,
        text.encodeToByteArray(),
        options.voice?.encodeToByteArray(),
        options.speaker,
        options.speakerRate,
        options.language?.encodeToByteArray(),
        options.seed,
    )

    override fun next(tts: Long): RawSpeechChunk {
        val out = IntArray(KggmlLlamaMtmdJni.TTS_NEXT_COUNT)
        val samples = KggmlLlamaMtmdJni.nativeTtsNext(tts, out)
        return RawSpeechChunk(out[0], samples ?: FloatArray(0), out[1] != 0)
    }

    override fun requestAbort(tts: Long): Unit = KggmlLlamaMtmdJni.nativeTtsRequestAbort(tts)

    override fun clearAbort(tts: Long): Unit = KggmlLlamaMtmdJni.nativeTtsClearAbort(tts)
}

internal actual fun platformSpeechBridge(): NativeSpeechBridge = JniSpeechBridge
