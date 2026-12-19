package com.donfuldauer.kggml.transcribe

import cnames.structs.kggml_pcm_resampler
import cnames.structs.kggml_transcribe_context
import com.donfuldauer.kggml.runtime.cinterop.kggml_runtime_last_error
import com.donfuldauer.kggml.transcribe.cinterop.KGGML_PCM_F32
import com.donfuldauer.kggml.transcribe.cinterop.KGGML_RESAMPLE_SINC
import com.donfuldauer.kggml.transcribe.cinterop.KGGML_TRANSCRIBE_SAMPLE_RATE
import com.donfuldauer.kggml.transcribe.cinterop.kggml_pcm_convert
import com.donfuldauer.kggml.transcribe.cinterop.kggml_pcm_resampled_length
import com.donfuldauer.kggml.transcribe.cinterop.kggml_pcm_resampler_create
import com.donfuldauer.kggml.transcribe.cinterop.kggml_pcm_resampler_flush
import com.donfuldauer.kggml.transcribe.cinterop.kggml_pcm_resampler_free
import com.donfuldauer.kggml.transcribe.cinterop.kggml_pcm_resampler_max_output
import com.donfuldauer.kggml.transcribe.cinterop.kggml_pcm_resampler_process
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_abort_requested
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_backend_name
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_clear_abort
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_context_default_params
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_context_params
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_detected_language
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_detects_language
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_families
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_free
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_init_from_file
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_language
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_language_count
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_last_error
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_model_family
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_model_variant
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_request_abort
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_run
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_segment
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_segment_count
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_stream_begin
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_stream_chunk_count
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_stream_chunk_ms
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_stream_feed
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_stream_finalize
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_stream_reset
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_stream_text
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_supports_streaming
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_text
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_truncated
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_upstream_commit
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_upstream_version
import com.donfuldauer.kggml.transcribe.cinterop.kggml_transcribe_version
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.CPointerVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.LongVar
import kotlinx.cinterop.MemScope
import kotlinx.cinterop.ULongVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.cstr
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.toCPointer
import kotlinx.cinterop.toKString
import kotlinx.cinterop.toLong
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.strlen

/**
 * [NativeTranscribeBridge] calling the `kggml_transcribe.h` C ABI and the runtime's `kggml_pcm.h` directly through
 * Kotlin/Native cinterop.
 *
 * Audio arrays are pinned (`usePinned`, which does not block the GC) for the call and read in place, never copied.
 * Native text is borrowed by the C ABI and copied into a `ByteArray` right away. Every C entry point catches C++
 * exceptions and returns a status code, so nothing can unwind into Kotlin/Native frames. The library is linked
 * statically through this module's klib (`libkggml_transcribe.a`), so there is nothing to load at runtime.
 */
@OptIn(ExperimentalForeignApi::class)
@Suppress("TooManyFunctions") // One function per C ABI entry point.
internal object AppleTranscribeBridge : NativeTranscribeBridge {
    override fun moduleVersion(): String = kggml_transcribe_version()?.toKString().orEmpty()

    override fun upstreamVersion(): String = kggml_transcribe_upstream_version()?.toKString().orEmpty()

    override fun upstreamCommit(): String = kggml_transcribe_upstream_commit()?.toKString().orEmpty()

    override fun families(): String = kggml_transcribe_families()?.toKString().orEmpty()

    override fun statusName(status: Int): String = STATUS_NAMES[status] ?: "KGGML_STATUS_$status"

    override fun lastError(): String = kggml_transcribe_last_error()?.toKString().orEmpty()

    // kggml_runtime_last_error() is declared in kggml_runtime.h, whose bindings live in :kggml-runtime's cinterop klib
    // (cinterop does not regenerate a dependency's declarations; kggml_pcm.h is not in that klib, so it is bound here).
    override fun runtimeLastError(): String = kggml_runtime_last_error()?.toKString().orEmpty()

    override fun init(params: RawContextParams): RawHandleResult = memScoped {
        // An embedded NUL would cut the C string short and load the file its prefix names (rejected as by the JNI bridge).
        if ('\u0000' in params.modelPath) return@memScoped RawHandleResult(TranscribeStatus.INVALID_ARGUMENT, 0L)
        val p = alloc<kggml_transcribe_context_params>()
        val defaults = kggml_transcribe_context_default_params(p.ptr).toInt()
        if (defaults != TranscribeStatus.OK) return@memScoped RawHandleResult(defaults, 0L)
        p.backend = params.backend
        p.n_threads = params.threads
        p.use_mmap = if (params.useMmap) 1 else 0
        val out = alloc<CPointerVar<kggml_transcribe_context>>()
        val status = kggml_transcribe_init_from_file(params.modelPath.cstr.ptr, p.ptr, out.ptr).toInt()
        RawHandleResult(status, if (status == TranscribeStatus.OK) out.value.toLong() else 0L)
    }

    override fun free(context: Long) = kggml_transcribe_free(contextPtr(context))

    override fun modelInfo(context: Long): RawModelInfo = memScoped {
        val ctx = contextPtr(context)
        val family = alloc<CPointerVar<ByteVar>>()
        val variant = alloc<CPointerVar<ByteVar>>()
        val backend = alloc<CPointerVar<ByteVar>>()
        val languages = alloc<IntVar>()
        val detects = alloc<IntVar>()
        val streams = alloc<IntVar>()
        val statuses = intArrayOf(
            kggml_transcribe_model_family(ctx, family.ptr).toInt(),
            kggml_transcribe_model_variant(ctx, variant.ptr).toInt(),
            kggml_transcribe_backend_name(ctx, backend.ptr).toInt(),
            kggml_transcribe_language_count(ctx, languages.ptr).toInt(),
            kggml_transcribe_detects_language(ctx, detects.ptr).toInt(),
            kggml_transcribe_supports_streaming(ctx, streams.ptr).toInt(),
        )
        val failed = statuses.firstOrNull { it != TranscribeStatus.OK }
        if (failed != null) return@memScoped RawModelInfo(failed)
        RawModelInfo(
            status = TranscribeStatus.OK,
            family = family.value.bytes(),
            variant = variant.value.bytes(),
            backendName = backend.value.bytes(),
            languageCount = languages.value,
            detectsLanguage = detects.value != 0,
            supportsStreaming = streams.value != 0,
        )
    }

    override fun language(context: Long, index: Int): RawTextResult = memScoped {
        val out = alloc<CPointerVar<ByteVar>>()
        val status = kggml_transcribe_language(contextPtr(context), index, out.ptr).toInt()
        RawTextResult(status, if (status == TranscribeStatus.OK) out.value.bytes() else null)
    }

    override fun run(context: Long, samples: FloatArray, count: Int, language: String?): Int = memScoped {
        if (count < 0 || count > samples.size) return@memScoped TranscribeStatus.INVALID_ARGUMENT
        val lang = languageArg(language) ?: return@memScoped TranscribeStatus.INVALID_ARGUMENT
        if (count == 0) return@memScoped kggml_transcribe_run(contextPtr(context), null, 0u, lang.value).toInt()
        samples.usePinned { pinned ->
            kggml_transcribe_run(contextPtr(context), pinned.addressOf(0), count.toULong(), lang.value).toInt()
        }
    }

    override fun result(context: Long): RawRunResult = memScoped {
        val ctx = contextPtr(context)
        val text = alloc<CPointerVar<ByteVar>>()
        val language = alloc<CPointerVar<ByteVar>>()
        val truncated = alloc<IntVar>()
        val segments = alloc<IntVar>()
        val statuses = intArrayOf(
            kggml_transcribe_text(ctx, text.ptr).toInt(),
            kggml_transcribe_detected_language(ctx, language.ptr).toInt(),
            kggml_transcribe_truncated(ctx, truncated.ptr).toInt(),
            kggml_transcribe_segment_count(ctx, segments.ptr).toInt(),
        )
        val failed = statuses.firstOrNull { it != TranscribeStatus.OK }
        if (failed != null) return@memScoped RawRunResult(failed)
        RawRunResult(
            status = TranscribeStatus.OK,
            text = text.value.bytes(),
            language = language.value.bytes(),
            truncated = truncated.value != 0,
            segmentCount = segments.value,
        )
    }

    override fun segment(context: Long, index: Int): RawSegment = memScoped {
        val text = alloc<CPointerVar<ByteVar>>()
        val start = alloc<LongVar>()
        val end = alloc<LongVar>()
        val status = kggml_transcribe_segment(contextPtr(context), index, text.ptr, start.ptr, end.ptr).toInt()
        if (status != TranscribeStatus.OK) return@memScoped RawSegment(status)
        RawSegment(status, text.value.bytes(), start.value, end.value)
    }

    override fun streamBegin(context: Long, language: String?, minDecodeIntervalMs: Int, chunkMs: Int): Int = memScoped {
        val lang = languageArg(language) ?: return@memScoped TranscribeStatus.INVALID_ARGUMENT
        kggml_transcribe_stream_begin(contextPtr(context), lang.value, minDecodeIntervalMs, chunkMs).toInt()
    }

    override fun streamChunkCount(context: Long): RawIntResult = memScoped {
        val out = alloc<IntVar>()
        val status = kggml_transcribe_stream_chunk_count(contextPtr(context), out.ptr).toInt()
        RawIntResult(status, if (status == TranscribeStatus.OK) out.value else 0)
    }

    override fun streamChunkMs(context: Long, index: Int): RawIntResult = memScoped {
        val out = alloc<IntVar>()
        val status = kggml_transcribe_stream_chunk_ms(contextPtr(context), index, out.ptr).toInt()
        RawIntResult(status, if (status == TranscribeStatus.OK) out.value else 0)
    }

    override fun streamFeed(context: Long, samples: FloatArray, offset: Int, count: Int): RawFeedResult = memScoped {
        if (offset < 0 || count <= 0 || offset > samples.size - count) {
            return@memScoped RawFeedResult(TranscribeStatus.INVALID_ARGUMENT)
        }
        val changed = alloc<IntVar>()
        val status = samples.usePinned { pinned ->
            kggml_transcribe_stream_feed(contextPtr(context), pinned.addressOf(offset), count.toULong(), changed.ptr)
                .toInt()
        }
        RawFeedResult(status, status == TranscribeStatus.OK && changed.value != 0)
    }

    override fun streamFinalize(context: Long): Int = kggml_transcribe_stream_finalize(contextPtr(context)).toInt()

    override fun streamReset(context: Long): Int = kggml_transcribe_stream_reset(contextPtr(context)).toInt()

    override fun streamText(context: Long): RawStreamText = memScoped {
        val committed = alloc<CPointerVar<ByteVar>>()
        val committedBytes = alloc<ULongVar>()
        val tentative = alloc<CPointerVar<ByteVar>>()
        val tentativeBytes = alloc<ULongVar>()
        val status = kggml_transcribe_stream_text(
            contextPtr(context),
            committed.ptr,
            committedBytes.ptr,
            tentative.ptr,
            tentativeBytes.ptr,
        ).toInt()
        if (status != TranscribeStatus.OK) return@memScoped RawStreamText(status)
        RawStreamText(
            status,
            committed.value.bytes(committedBytes.value),
            tentative.value.bytes(tentativeBytes.value),
        )
    }

    override fun requestAbort(context: Long) = kggml_transcribe_request_abort(contextPtr(context))

    override fun clearAbort(context: Long) = kggml_transcribe_clear_abort(contextPtr(context))

    override fun abortRequested(context: Long): Boolean = kggml_transcribe_abort_requested(contextPtr(context)) != 0

    override fun pcmResampledLength(frames: Long, sampleRate: Int): Long = memScoped {
        if (frames < 0) return@memScoped -1L
        val out = alloc<ULongVar>()
        val status = kggml_pcm_resampled_length(frames.toULong(), sampleRate, KGGML_TRANSCRIBE_SAMPLE_RATE, out.ptr)
        if (status.toInt() != TranscribeStatus.OK || out.value > Long.MAX_VALUE.toULong()) -1L else out.value.toLong()
    }

    override fun pcmConvert(input: FloatArray, frames: Int, channels: Int, sampleRate: Int, output: FloatArray): RawIntResult =
        memScoped {
            if (!fits(input, frames, channels, minFrames = 0) || output.isEmpty()) {
                return@memScoped RawIntResult(TranscribeStatus.INVALID_ARGUMENT)
            }
            val written = alloc<ULongVar>()
            val status = pinnedPair(input, output) { src, dst ->
                kggml_pcm_convert(
                    src,
                    KGGML_PCM_F32.toInt(),
                    frames.toULong(),
                    channels,
                    sampleRate,
                    KGGML_TRANSCRIBE_SAMPLE_RATE,
                    KGGML_RESAMPLE_SINC.toInt(),
                    dst,
                    output.size.toULong(),
                    written.ptr,
                ).toInt()
            }
            intResult(status, written.value)
        }

    override fun resamplerCreate(sampleRate: Int, channels: Int): RawHandleResult = memScoped {
        val out = alloc<CPointerVar<kggml_pcm_resampler>>()
        val status = kggml_pcm_resampler_create(
            sampleRate,
            KGGML_TRANSCRIBE_SAMPLE_RATE,
            channels,
            KGGML_PCM_F32.toInt(),
            KGGML_RESAMPLE_SINC.toInt(),
            out.ptr,
        ).toInt()
        RawHandleResult(status, if (status == TranscribeStatus.OK) out.value.toLong() else 0L)
    }

    override fun resamplerFree(resampler: Long) = kggml_pcm_resampler_free(resamplerPtr(resampler))

    override fun resamplerMaxOutput(resampler: Long, frames: Int): Long = memScoped {
        if (frames < 0) return@memScoped -1L
        val out = alloc<ULongVar>()
        val status = kggml_pcm_resampler_max_output(resamplerPtr(resampler), frames.toULong(), out.ptr).toInt()
        if (status != TranscribeStatus.OK || out.value > Long.MAX_VALUE.toULong()) -1L else out.value.toLong()
    }

    override fun resamplerProcess(
        resampler: Long,
        input: FloatArray,
        frames: Int,
        channels: Int,
        output: FloatArray,
    ): RawIntResult = memScoped {
        if (!fits(input, frames, channels, minFrames = 1) || output.isEmpty()) {
            return@memScoped RawIntResult(TranscribeStatus.INVALID_ARGUMENT)
        }
        val written = alloc<ULongVar>()
        val status = pinnedPair(input, output) { src, dst ->
            kggml_pcm_resampler_process(
                resamplerPtr(resampler),
                src,
                frames.toULong(),
                dst,
                output.size.toULong(),
                written.ptr,
            ).toInt()
        }
        intResult(status, written.value)
    }

    override fun resamplerFlush(resampler: Long, output: FloatArray): RawIntResult = memScoped {
        val written = alloc<ULongVar>()
        if (output.isEmpty()) {
            val status = kggml_pcm_resampler_flush(resamplerPtr(resampler), null, 0u, written.ptr).toInt()
            return@memScoped intResult(status, written.value)
        }
        val status = output.usePinned { pinned ->
            kggml_pcm_resampler_flush(resamplerPtr(resampler), pinned.addressOf(0), output.size.toULong(), written.ptr)
                .toInt()
        }
        intResult(status, written.value)
    }

    /** The language argument: a C string, `null` for none, or `null` itself when it holds an embedded NUL. */
    private fun MemScope.languageArg(language: String?): LanguageArg? = when {
        language == null -> LanguageArg(null)
        '\u0000' in language -> null
        else -> LanguageArg(language.cstr.ptr)
    }

    private class LanguageArg(val value: CPointer<ByteVar>?)

    private inline fun <T> pinnedPair(
        input: FloatArray,
        output: FloatArray,
        call: (CPointer<*>, CPointer<kotlinx.cinterop.FloatVar>) -> T,
    ): T = input.usePinned { src -> output.usePinned { dst -> call(src.addressOf(0), dst.addressOf(0)) } }

    /** `true` when [input] holds [frames] (at least [minFrames]) interleaved frames of [channels] (at least 1). */
    private fun fits(input: FloatArray, frames: Int, channels: Int, minFrames: Int): Boolean =
        frames >= minFrames && channels > 0 && frames.toLong() * channels <= input.size

    private fun intResult(status: Int, written: ULong): RawIntResult = when {
        status != TranscribeStatus.OK -> RawIntResult(status)
        written > Int.MAX_VALUE.toULong() -> RawIntResult(TranscribeStatus.NATIVE_FAILURE)
        else -> RawIntResult(status, written.toInt())
    }

    /** Copies a borrowed NUL-terminated (or [length]-byte) native string; `null` reads as empty. */
    private fun CPointer<ByteVar>?.bytes(length: ULong? = null): ByteArray {
        if (this == null) return ByteArray(0)
        val size = length ?: strlen(this)
        return if (size == 0uL) ByteArray(0) else readBytes(size.toInt())
    }

    private fun contextPtr(handle: Long): CPointer<kggml_transcribe_context>? = handle.toCPointer()

    private fun resamplerPtr(handle: Long): CPointer<kggml_pcm_resampler>? = handle.toCPointer()

    // kggml_status_name() is bound by :kggml-runtime's cinterop, not this one.
    private val STATUS_NAMES: Map<Int, String> = mapOf(
        0 to "KGGML_STATUS_OK",
        1 to "KGGML_STATUS_MODEL_LOAD_FAILED",
        2 to "KGGML_STATUS_INVALID_ARGUMENT",
        3 to "KGGML_STATUS_BACKEND_UNAVAILABLE",
        4 to "KGGML_STATUS_OUT_OF_MEMORY",
        5 to "KGGML_STATUS_CANCELLED",
        6 to "KGGML_STATUS_NATIVE_FAILURE",
        100 to "KGGML_STATUS_NOT_INITIALIZED",
        101 to "KGGML_STATUS_BUFFER_TOO_SMALL",
        102 to "KGGML_STATUS_UNKNOWN",
    )
}

internal actual fun createPlatformTranscribeBridge(): NativeTranscribeBridge = AppleTranscribeBridge
