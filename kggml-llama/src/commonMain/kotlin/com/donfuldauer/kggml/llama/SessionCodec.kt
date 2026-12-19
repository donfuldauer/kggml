package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.OutOfMemoryException

/**
 * Binary container of a [LlamaEngine] session: the token history held in the KV cache plus llama.cpp's serialized
 * sequence state (`llama_state_seq_get_data`).
 *
 * Layout (little-endian):
 * ```
 * magic "KGLS" | u32 version (3) | i32 n_vocab | i32 n_embd | i32 n_layer | i32 type_k | i32 type_v
 *   | u64 adapter_digest | i32 n_tokens | i32 tokens[n_tokens] | u32 native_size | u32 crc32(native)
 *   | u8 native[native_size]
 * ```
 * Version 1 (before #295) has no `type_k` / `type_v` and decodes as F16 / F16, the only KV cache types then. Versions 1
 * and 2 (before #296) have no `adapter_digest` and decode with digest `0`: no active LoRA adapter ([LoraDigest]).
 * The model fingerprint (`n_vocab`, `n_embd`, `n_layer`) rejects sessions saved with a different model, the KV cache
 * types ([CacheTypes], ggml type ids) sessions saved by an engine with other cache types, and the
 * CRC-32 rejects damaged payloads, before llama.cpp parses any of it (upstream trusts the sizes inside the payload,
 * so corrupt data could otherwise request huge allocations). It is an integrity check, not authentication: only
 * restore sessions from trusted storage.
 */
internal object SessionCodec {
    private val MAGIC = byteArrayOf('K'.code.toByte(), 'G'.code.toByte(), 'L'.code.toByte(), 'S'.code.toByte())
    const val VERSION: Int = 3
    private const val VERSION_1 = 1
    private const val VERSION_2 = 2

    /** magic, version, fingerprint, n_tokens; version 2 adds type_k, type_v; version 3 the adapter digest. */
    private const val HEADER_SIZE_V1 = 4 + 4 * 5
    private const val HEADER_SIZE_V2 = HEADER_SIZE_V1 + 4 * 2
    private const val HEADER_SIZE = HEADER_SIZE_V2 + 8

    /** u32 native_size, u32 crc32: the fixed fields after the tokens. */
    private const val TRAILER_SIZE = 8

    /** The largest `ByteArray` every JVM allocates (some reserve a few header words). */
    private const val MAX_ARRAY_SIZE = Int.MAX_VALUE - 8

    /** Mask of the low half of the adapter digest, read as two `i32`s. */
    private const val LOW_32_BITS = 0xFFFFFFFFL

    /** `GGML_TYPE_F16`: the KV cache type of every version 1 session. */
    private const val GGML_TYPE_F16 = 1

    /** Identifies the model a session belongs to. */
    data class Fingerprint(val vocabularySize: Int, val embeddingSize: Int, val layerCount: Int)

    /** The KV cache storage types (ggml type ids, `type_k` / `type_v`) of the context a session was saved from. */
    data class CacheTypes(val key: Int, val value: Int) {
        override fun toString(): String = "${typeName(key)} / ${typeName(value)}"

        /** "K cache <key> / V cache <value>". */
        fun describe(): String = "K cache ${typeName(key)} / V cache ${typeName(value)}"

        private fun typeName(id: Int): String = KvCacheType.fromGgmlTypeId(id)?.nativeName ?: "ggml type $id"

        companion object {
            /** F16 / F16, the default (and the only types of version 1 sessions). */
            val F16: CacheTypes = CacheTypes(GGML_TYPE_F16, GGML_TYPE_F16)

            /** The types of [config]. */
            fun of(config: KvCacheConfig): CacheTypes = CacheTypes(config.keyType.ggmlTypeId, config.valueType.ggmlTypeId)
        }
    }

    /** CRC-32 (IEEE 802.3, as zlib's `crc32`). */
    fun crc32(data: ByteArray): Int {
        var crc = -1
        for (b in data) crc = CRC_TABLE[(crc xor b.toInt()) and 0xFF] xor (crc ushr 8)
        return crc.inv()
    }

    private val CRC_TABLE = IntArray(256) { n ->
        var c = n
        repeat(8) { c = if (c and 1 != 0) (c ushr 1) xor 0xEDB88320.toInt() else c ushr 1 }
        c
    }

    class Session(
        val fingerprint: Fingerprint,
        val cacheTypes: CacheTypes,
        val tokens: IntArray,
        val nativeState: ByteArray,
        /** [LoraDigest.of] the adapters active when the session was saved (`0`: none). */
        val adapterDigest: Long = 0L,
    ) {
        /**
         * @throws InvalidInputException if the session was saved with other KV cache types than [engine]'s, or with other
         *   active LoRA adapters than those of [adapterDigest] ([LoraDigest]).
         */
        fun requireCacheTypes(engine: CacheTypes, adapterDigest: Long = 0L) {
            if (cacheTypes != engine) {
                throw InvalidInputException("session was saved with ${cacheTypes.describe()}; this engine uses $engine")
            }
            if (adapterDigest != this.adapterDigest) {
                throw InvalidInputException("session was saved with different LoRA adapters or scales")
            }
        }
    }

    /** @throws OutOfMemoryException if the container would not fit a `ByteArray` ([encodedSize]). */
    fun encode(
        fingerprint: Fingerprint,
        cacheTypes: CacheTypes,
        tokens: IntArray,
        nativeState: ByteArray,
        adapterDigest: Long = 0L,
    ): ByteArray {
        val out = ByteArray(encodedSize(tokens.size, nativeState.size))
        var p = 0
        fun i32(v: Int) {
            out[p] = v.toByte()
            out[p + 1] = (v ushr 8).toByte()
            out[p + 2] = (v ushr 16).toByte()
            out[p + 3] = (v ushr 24).toByte()
            p += 4
        }
        MAGIC.copyInto(out, 0)
        p = 4
        i32(VERSION)
        i32(fingerprint.vocabularySize)
        i32(fingerprint.embeddingSize)
        i32(fingerprint.layerCount)
        i32(cacheTypes.key)
        i32(cacheTypes.value)
        i32(adapterDigest.toInt())
        i32((adapterDigest ushr Int.SIZE_BITS).toInt())
        i32(tokens.size)
        tokens.forEach(::i32)
        i32(nativeState.size)
        i32(crc32(nativeState))
        nativeState.copyInto(out, p)
        return out
    }

    /**
     * The size of the container [encode] writes for [tokenCount] tokens and a native state of [nativeSize] bytes.
     *
     * @throws OutOfMemoryException if it does not fit a `ByteArray` (as the bridges report a native state they cannot
     *   return).
     */
    fun encodedSize(tokenCount: Int, nativeSize: Int): Int {
        val size = HEADER_SIZE.toLong() + 4L * tokenCount + TRAILER_SIZE + nativeSize
        if (size > MAX_ARRAY_SIZE) throw OutOfMemoryException("session state is too large to serialize ($size bytes)")
        return size.toInt()
    }

    /** @throws InvalidInputException if [data] is not a well-formed session container. */
    fun decode(data: ByteArray): Session {
        val r = Reader(data)
        val version = r.header()
        val fingerprint = Fingerprint(r.i32(), r.i32(), r.i32())
        val cacheTypes = if (version == VERSION_1) CacheTypes.F16 else CacheTypes(r.i32(), r.i32())
        val adapterDigest = if (version == VERSION) (r.i32().toLong() and LOW_32_BITS) or (r.i32().toLong() shl Int.SIZE_BITS) else 0L
        val count = r.i32()
        if (count < 0 || count.toLong() * 4 > r.remaining - 8) fail("token count $count exceeds the data")
        val tokens = IntArray(count) { r.i32() }
        val nativeSize = r.i32()
        val crc = r.i32()
        if (nativeSize < 0 || nativeSize != r.remaining) fail("native state size $nativeSize does not match the data")
        val native = data.copyOfRange(data.size - nativeSize, data.size)
        if (crc32(native) != crc) fail("KV-cache payload checksum mismatch (damaged data)")
        return Session(fingerprint, cacheTypes, tokens, native, adapterDigest)
    }

    /**
     * [decode]s [data] for an engine with [fingerprint], [cacheTypes], the LoRA adapters of [adapterDigest] and a
     * context of [contextLength] tokens ([LlamaEngine.restoreSession]).
     *
     * @throws InvalidInputException if [data] is malformed or was saved by an engine it cannot be restored into.
     */
    fun decodeFor(data: ByteArray, fingerprint: Fingerprint, cacheTypes: CacheTypes, adapterDigest: Long, contextLength: Int): Session {
        val decoded = decode(data)
        if (decoded.fingerprint != fingerprint) {
            throw InvalidInputException("session was saved with a different model (${decoded.fingerprint} != $fingerprint)")
        }
        decoded.requireCacheTypes(cacheTypes, adapterDigest)
        if (decoded.tokens.size > contextLength) {
            throw InvalidInputException("session holds ${decoded.tokens.size} tokens; the context fits $contextLength")
        }
        return decoded
    }

    private fun fail(reason: String): Nothing = throw InvalidInputException("Invalid LlamaEngine session data: $reason")

    /** Little-endian reader of a session container. */
    private class Reader(private val data: ByteArray) {
        private var p = 0
        val remaining: Int get() = data.size - p

        /** Checks the magic and that [data] holds at least the header of its version; returns the version. */
        fun header(): Int {
            if (data.size < HEADER_SIZE_V1 + TRAILER_SIZE) fail("too short (${data.size} bytes)")
            for (i in MAGIC.indices) if (data[i] != MAGIC[i]) fail("bad magic")
            p = MAGIC.size
            val version = i32()
            val headerSize = when (version) {
                VERSION -> HEADER_SIZE
                VERSION_2 -> HEADER_SIZE_V2
                VERSION_1 -> HEADER_SIZE_V1
                else -> fail("unsupported version $version")
            }
            if (data.size < headerSize + TRAILER_SIZE) fail("too short (${data.size} bytes)")
            return version
        }

        fun i32(): Int {
            val v = (data[p].toInt() and 0xFF) or ((data[p + 1].toInt() and 0xFF) shl 8) or
                ((data[p + 2].toInt() and 0xFF) shl 16) or ((data[p + 3].toInt() and 0xFF) shl 24)
            p += Int.SIZE_BYTES
            return v
        }
    }
}
