package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ComputeBackend
import kotlin.concurrent.atomics.AtomicReference

/**
 * The LoRA adapters of one [LlamaEngine] (#296): their native handles, identities and current scales. Every method
 * except [scales] runs on the engine thread.
 */
internal class LlamaLoras(
    adapters: List<LlamaLoraAdapter>,
    /** The engine's contexts (`0` = not created) that [apply] sets the scales on. */
    private val contexts: () -> LongArray,
    /** Clears the engine's session: its KV cache was computed with the previous weights. */
    private val invalidate: (NativeLlamaBridge) -> Unit,
) {
    /** A snapshot: a caller mutating the list it passed in the options changes nothing. */
    private val adapters: List<LlamaLoraAdapter> = adapters.toList()
    private var handles: LongArray = LongArray(0)
    private var identities: LongArray = LongArray(0)
    private val current = AtomicReference(this.adapters.map { it.scale })

    /** A failed [apply] could not restore the previous scales: the contexts may disagree with [scales] ([reconcile]). */
    private var inconsistent = false

    /** [LoraDigest.of] the active adapters, saved with every session. */
    var digest: Long = 0L
        private set

    /** The current scale of each adapter, in order; readable from any thread. */
    val scales: List<Float> get() = current.load()

    /**
     * Returns a copy of [scales].
     *
     * @throws IllegalArgumentException unless [scales] has one finite value per adapter.
     */
    fun validate(scales: List<Float>): List<Float> {
        require(scales.size == adapters.size) { "expected ${adapters.size} scales (one per LoRA adapter), got ${scales.size}" }
        scales.forEachIndexed { i, scale -> require(scale.isFinite()) { "scale $i must be finite, was $scale" } }
        return scales.toList()
    }

    /**
     * Loads every adapter for [model]. [handles] holds each loaded one as it goes, so [free] releases them when a later
     * one fails. An adapter failure is never a backend failure: the caller does not fall back.
     */
    fun load(bridge: NativeLlamaBridge, model: Long, backend: ComputeBackend) {
        handles = LongArray(adapters.size)
        identities = LongArray(adapters.size)
        adapters.forEachIndexed { i, adapter ->
            val loaded = bridge.loraLoad(model, adapter.path)
            bridge.check(loaded.status, "kggml_llama_lora_load", backend)
            handles[i] = loaded.handle
            val info = bridge.loraInfo(loaded.handle)
            bridge.check(info.status, "kggml_llama_lora_get_info", backend)
            identities[i] = info.identity
        }
        digest = LoraDigest.of(identities, scales)
    }

    /**
     * Sets the current scales on a newly created [context] and returns it; frees it and rethrows if that fails, so the
     * engine never keeps a context without its adapters.
     */
    fun adopt(bridge: NativeLlamaBridge, context: Long): Long {
        runCatching { setOn(bridge, context) }.onFailure { failure ->
            bridge.contextFree(context)
            throw failure
        }
        return context
    }

    /** Sets the adapters with [scales] on [context]; nothing without adapters. */
    fun setOn(bridge: NativeLlamaBridge, context: Long, scales: List<Float> = this.scales) {
        if (handles.isEmpty()) return
        bridge.check(bridge.contextSetLoras(context, handles, scales.toFloatArray()), "kggml_llama_context_set_loras")
    }

    /**
     * Applies [scales] to the [contexts]. When the active adapters or their scales change it calls [invalidate], also
     * after a failure, which restores the previous scales and rethrows. If that restore fails too, the contexts may
     * disagree with [scales]: every later engine call first [reconcile]s them.
     */
    fun apply(bridge: NativeLlamaBridge, scales: List<Float>) {
        val previous = this.scales
        if (!inconsistent && (handles.isEmpty() || LoraDigest.active(previous) == LoraDigest.active(scales))) {
            current.store(scales) // the same active adapters and scales: the session stays valid
            return
        }
        val live = contexts().filter { it != 0L }
        runCatching { live.forEach { setOn(bridge, it, scales) } }.onFailure { failure ->
            inconsistent = runCatching { live.forEach { setOn(bridge, it, previous) } }.onFailure(failure::addSuppressed).isFailure
            runCatching { invalidate(bridge) }.onFailure(failure::addSuppressed)
            throw failure
        }
        inconsistent = false
        current.store(scales)
        digest = LoraDigest.of(identities, scales)
        invalidate(bridge)
    }

    /**
     * Sets the current [scales] on every context again if a failed [apply] left them inconsistent (clearing the
     * session); a no-op otherwise. Throws (and stays inconsistent) if that fails as well, so the engine refuses work
     * until its contexts match [scales].
     */
    fun reconcile(bridges: LlamaBridgeHolder) {
        if (inconsistent) apply(bridges.get(), scales)
    }

    /** Frees every adapter: after every context they were set on, before their model. */
    fun free(bridge: NativeLlamaBridge) {
        handles.forEach { if (it != 0L) bridge.loraFree(it) }
        handles = LongArray(0)
    }
}

/**
 * The active LoRA adapters of a [LlamaEngine] (#296) as the engine compares them: an adapter is active when its scale
 * is not `0`. [of] is the digest saved with every session ([SessionCodec]), so a session only restores on an engine
 * whose active adapters and scales are the ones it was computed with.
 */
internal object LoraDigest {
    private const val FNV_OFFSET: Long = -0x340d631b7bdddcdbL // 0xcbf29ce484222325
    private const val FNV_PRIME: Long = 0x100000001b3L
    private const val BYTE_MASK: Long = 0xFF
    private const val BITS_PER_BYTE = 8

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
        fun bytes(value: Long, count: Int) {
            for (k in 0 until count) hash = (hash xor ((value ushr (BITS_PER_BYTE * k)) and BYTE_MASK)) * FNV_PRIME
        }
        for ((i, scale) in active) {
            bytes(identities[i], Long.SIZE_BYTES)
            bytes(scale.toRawBits().toLong(), Int.SIZE_BYTES)
        }
        return hash
    }
}
