package com.donfuldauer.kggml.llama

/**
 * The active LoRA adapters of a [LlamaEngine] (#296) as the engine compares them: an adapter is active when its scale
 * is not `0`. [of] is the digest saved with every session ([SessionCodec]), so a session only restores on an engine
 * whose active adapters and scales are the ones it was computed with.
 */
internal object LoraDigest {
    private const val FNV_OFFSET: Long = -0x340d631b7bdddcdbL // 0xcbf29ce484222325
    private const val FNV_PRIME: Long = 0x100000001b3L

    /** The active adapters: (index, scale) of every non-zero scale, in order. */
    fun active(scales: List<Float>): List<Pair<Int, Float>> =
        scales.withIndex().filter { (_, scale) -> scale != 0f }.map { (i, scale) -> i to scale }

    /**
     * FNV-1a 64 over (identity as 8 little-endian bytes, `Float.toRawBits(scale)` as 4 little-endian bytes) of every
     * active adapter, in order; `0` when none is active.
     */
    fun of(identities: LongArray, scales: List<Float>): Long {
        require(identities.size == scales.size) { "${identities.size} identities, ${scales.size} scales" }
        val active = active(scales)
        if (active.isEmpty()) return 0L
        var hash = FNV_OFFSET
        fun byte(b: Int) {
            hash = (hash xor (b.toLong() and 0xFF)) * FNV_PRIME
        }
        for ((i, scale) in active) {
            val identity = identities[i]
            for (k in 0 until Long.SIZE_BYTES) byte((identity ushr (8 * k)).toInt())
            val bits = scale.toRawBits()
            for (k in 0 until Int.SIZE_BYTES) byte(bits ushr (8 * k))
        }
        return hash
    }
}
