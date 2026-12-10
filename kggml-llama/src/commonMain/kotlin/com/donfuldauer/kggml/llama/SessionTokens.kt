package com.donfuldauer.kggml.llama

import kotlin.concurrent.atomics.AtomicInt

/**
 * The token history of a [LlamaEngine] session: the token in each KV-cache position `0 until length` of sequence 0
 * (an image embedding position holds a value that is never a token id). Written only on the engine thread; [size] is
 * readable from any thread.
 */
internal class SessionTokens {
    private var tokens = IntArray(INITIAL_CAPACITY)
    private val published = AtomicInt(0)

    /** Number of positions held (engine thread). */
    var length: Int = 0
        private set

    /** [length] as last published, safe from any thread. */
    val size: Int get() = published.load()

    /** Replaces the history with the first [length] entries of [tokens] (taken over, not copied). */
    fun set(tokens: IntArray, length: Int) {
        this.tokens = tokens
        this.length = length
        published.store(length)
    }

    /** Empties the history, keeping its buffer. */
    fun clear() = set(tokens, 0)

    /** Appends `source[from, from + count)`. */
    fun append(source: IntArray, from: Int, count: Int) {
        if (length + count > tokens.size) tokens = tokens.copyOf(maxOf(tokens.size * 2, length + count))
        source.copyInto(tokens, length, from, from + count)
        length += count
        published.store(length)
    }

    /** Drops every position `>= newLength` (no-op when the history is shorter). */
    fun truncate(newLength: Int) {
        if (newLength < length) {
            length = newLength
            published.store(newLength)
        }
    }

    /** Length of the longest common prefix of the history and [other]. */
    fun commonPrefix(other: IntArray): Int {
        val limit = minOf(length, other.size)
        var n = 0
        while (n < limit && tokens[n] == other[n]) n++
        return n
    }

    /** The token at position [index] (`< length`). */
    operator fun get(index: Int): Int = tokens[index]

    /** `true` if a position `< length` holds [value]. */
    fun containsValue(value: Int): Boolean = (0 until length).any { tokens[it] == value }

    /** Removes positions `[from, from + count)`, moving the later ones down (a context shift). */
    fun remove(from: Int, count: Int) {
        tokens.copyInto(tokens, from, from + count, length)
        length -= count
        published.store(length)
    }

    /** A copy of the history. */
    fun snapshot(): IntArray = tokens.copyOf(length)

    private companion object {
        const val INITIAL_CAPACITY = 16
    }
}
