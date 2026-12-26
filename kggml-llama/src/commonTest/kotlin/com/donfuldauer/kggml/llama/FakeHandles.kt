package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.update
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicReference

/** The native handles of [FakeLlamaBridge]: every one allocated and not freed yet. */
internal abstract class FakeHandles {
    private val nextHandle = AtomicInt(1000)
    private val liveRef = AtomicReference<Map<Long, String>>(emptyMap())
    private val parents = AtomicReference<Map<Long, Long>>(emptyMap()) // of every handle ever allocated but the models

    /** The kinds of the freed handles, in order. */
    val frees = ConcurrentLog<String>()

    /** Live handles by kind ("model", "context", "sampler"). */
    val live: Map<Long, String> get() = liveRef.load()

    /** A new handle created from [parent], which must outlive it; `null` for a model. */
    fun alloc(kind: String, parent: Long?): Long {
        val h = nextHandle.addAndFetch(1).toLong()
        if (parent != null) parents.update { it + (h to parent) }
        liveRef.update { it + (h to kind) }
        return h
    }

    /** Whether a handle created from [h], directly or through another one, is live. Those of other models do not count. */
    protected fun hasLiveChildren(h: Long): Boolean {
        val parentOf = parents.load()
        return live.keys.any { child -> generateSequence(parentOf[child]) { parentOf[it] }.any { it == h } }
    }

    protected fun free(h: Long, kind: String) {
        liveRef.update { it - h }
        frees.add(kind)
    }

    fun checkLive(h: Long, kind: String) = check(live[h] == kind) { "$kind $h is not live" }
}

/** What [FakeLlamaBridge.score] reports for [request] with a vocabulary of [vocab] tokens. */
internal fun fakeScores(request: RawScoreRequest, vocab: Int): RawScoreResult = with(request) {
    val rows = tokens.size - firstScored + 1
    val out = RawScoreResult.allocate(rows, topK, queriesPerRow)
    val ranked = (0 until vocab).toList()
    for (row in 0 until rows) {
        val position = firstScored + row
        out.tokenLogProbabilities[row] = if (position < tokens.size) fakeLogProbability(row, tokens[position]) else Float.NaN
        ranked.sortedWith(compareByDescending<Int> { fakeLogProbability(row, it) }.thenBy { it }).take(topK).forEachIndexed { j, id ->
            out.topTokens[row * topK + j] = id
            out.topLogProbabilities[row * topK + j] = fakeLogProbability(row, id)
        }
        for (q in 0 until queriesPerRow) {
            out.queryLogProbabilities[row * queriesPerRow + q] = fakeLogProbability(row, queries[row * queriesPerRow + q])
        }
    }
    out
}

/** The positions [item] occupies, or `null` when it would not decode / convert. */
internal fun fakeMediaTokens(item: RawMedia): Int? = with(FakeLlamaBridge) {
    fun ByteArray.startsWith(magic: ByteArray) = size >= magic.size && magic.indices.all { this[it] == magic[it] }
    fun audioTokens(frames: Long, rate: Int): Int? {
        val converted = frames * AUDIO_RATE / rate
        return if (converted < 2) null else (((converted + AUDIO_CHUNK - 1) / AUDIO_CHUNK) * AUDIO_TOKENS).toInt()
    }
    when (item.kind) {
        RawMedia.KIND_IMAGE_RGB -> IMAGE_TOKENS.takeIf { (item.data as ByteArray).size == item.width * item.height * 3 }
        RawMedia.KIND_IMAGE_ENCODED -> IMAGE_TOKENS.takeIf { (item.data as ByteArray).startsWith(IMAGE_MAGIC) }
        RawMedia.KIND_AUDIO_PCM_F32 -> audioTokens((item.data as FloatArray).size.toLong() / item.channels, item.sampleRate)
        RawMedia.KIND_AUDIO_PCM_S16 -> audioTokens((item.data as ShortArray).size.toLong() / item.channels, item.sampleRate)
        RawMedia.KIND_AUDIO_ENCODED -> AUDIO_TOKENS.takeIf { (item.data as ByteArray).startsWith(AUDIO_MAGIC) }
        RawMedia.KIND_VIDEO_RGB -> (item.data as LlamaMultimodalVideo).frames
            .takeIf { frames -> frames.all { it.size == item.width * item.height * 3 } }
            ?.let { (it.size + 1) / 2 * IMAGE_TOKENS }
        else -> null
    }
}
