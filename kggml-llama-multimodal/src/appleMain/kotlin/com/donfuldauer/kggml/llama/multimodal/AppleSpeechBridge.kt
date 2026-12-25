package com.donfuldauer.kggml.llama.multimodal

import cnames.structs.kggml_llama_mtmd_tts
import com.donfuldauer.kggml.llama.multimodal.cinterop.KGGML_LLAMA_MEDIA_AUDIO_PCM_F32
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_media
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_last_error
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_begin
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_clear_abort
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_default_params
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_free
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_get_info
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_info
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_load
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_next
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_options
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_params
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_request_abort
import com.donfuldauer.kggml.llama.multimodal.cinterop.kggml_llama_mtmd_tts_voice_name
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.FloatVar
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.convert
import kotlinx.cinterop.cstr
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.toCPointer
import kotlinx.cinterop.toKString
import kotlinx.cinterop.toLong
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.memcpy
import platform.posix.size_tVar

/** [NativeSpeechBridge] calling the `kggml_llama_mtmd_tts.h` C ABI directly through Kotlin/Native cinterop. */
@OptIn(ExperimentalForeignApi::class)
internal object AppleSpeechBridge : NativeSpeechBridge {
    override fun lastError(): String = kggml_llama_mtmd_last_error()?.toKString().orEmpty()

    override fun load(params: RawSpeechParams): RawSpeechHandle = memScoped {
        val p = alloc<kggml_llama_mtmd_tts_params>()
        val defaults = kggml_llama_mtmd_tts_default_params(p.ptr).toInt()
        if (defaults != MTMD_STATUS_OK) return@memScoped RawSpeechHandle(defaults)
        p.backend = params.backend
        p.gpu_layers = params.gpuLayers
        p.n_threads = params.threads
        p.flash_attn = params.flashAttention
        p.use_mmap = if (params.useMmap) 1 else 0
        val out = alloc<CPointerVar<kggml_llama_mtmd_tts>>()
        val status = kggml_llama_mtmd_tts_load(params.modelPath, params.projectorPath, p.ptr, out.ptr).toInt()
        RawSpeechHandle(status, if (status == MTMD_STATUS_OK) out.value.toLong() else 0L)
    }

    override fun free(tts: Long): Unit = kggml_llama_mtmd_tts_free(pointer(tts))

    override fun info(tts: Long): RawSpeechInfo = memScoped {
        val info = alloc<kggml_llama_mtmd_tts_info>()
        val status = kggml_llama_mtmd_tts_get_info(pointer(tts), info.ptr).toInt()
        if (status != MTMD_STATUS_OK) return@memScoped RawSpeechInfo(status)
        val voices = List(info.n_voices) { kggml_llama_mtmd_tts_voice_name(pointer(tts), it)?.toKString().orEmpty() }
        RawSpeechInfo(status, info.sample_rate, voices, info.speaker_reference != 0)
    }

    override fun begin(tts: Long, text: String, options: RawSpeechOptions): Int = memScoped {
        val o = alloc<kggml_llama_mtmd_tts_options>()
        o.voice = options.voice?.cstr?.ptr
        o.language = options.language?.cstr?.ptr
        o.seed = options.seed.toUInt()
        o.speaker = null
        val size = text.encodeToByteArray().size
        val clip = options.speaker
        if (clip == null || clip.isEmpty()) {
            kggml_llama_mtmd_tts_begin(pointer(tts), text, size.convert(), o.ptr).toInt()
        } else {
            clip.usePinned { pinned ->
                val media = alloc<kggml_llama_media>()
                media.kind = KGGML_LLAMA_MEDIA_AUDIO_PCM_F32
                media.data = pinned.addressOf(0)
                media.size = (clip.size.toLong() * Float.SIZE_BYTES).convert()
                media.width = 0u
                media.height = 0u
                media.sample_rate = options.speakerRate
                media.channels = 1
                o.speaker = media.ptr
                kggml_llama_mtmd_tts_begin(pointer(tts), text, size.convert(), o.ptr).toInt()
            }
        }
    }

    override fun next(tts: Long): RawSpeechChunk = memScoped {
        val samples = alloc<CPointerVar<FloatVar>>()
        val count = alloc<size_tVar>()
        val done = alloc<IntVar>()
        val status = kggml_llama_mtmd_tts_next(pointer(tts), samples.ptr, count.ptr, done.ptr).toInt()
        val chunk = FloatArray(if (status == MTMD_STATUS_OK) count.value.toInt() else 0)
        if (chunk.isNotEmpty()) {
            chunk.usePinned {
                val _ = memcpy(it.addressOf(0), samples.value, (chunk.size.toLong() * Float.SIZE_BYTES).convert()) // = its target
            }
        }
        RawSpeechChunk(status, chunk, done.value != 0)
    }

    override fun requestAbort(tts: Long): Unit = kggml_llama_mtmd_tts_request_abort(pointer(tts))

    override fun clearAbort(tts: Long): Unit = kggml_llama_mtmd_tts_clear_abort(pointer(tts))

    private fun pointer(handle: Long): CPointer<kggml_llama_mtmd_tts>? = handle.toCPointer()
}

internal actual fun platformSpeechBridge(): NativeSpeechBridge = AppleSpeechBridge
