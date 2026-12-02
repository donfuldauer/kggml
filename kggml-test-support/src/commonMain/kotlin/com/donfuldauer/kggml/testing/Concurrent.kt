package com.donfuldauer.kggml.testing

import kotlin.concurrent.atomics.AtomicReference

/**
 * Lock-free append-only log readable from any thread: fake native bridges record their calls here, because the
 * engines call them from their own dedicated threads (several engines at once).
 */
public class ConcurrentLog<T> {
    private val ref = AtomicReference<List<T>>(emptyList())

    /** Snapshot of everything added so far, in order. */
    public val items: List<T> get() = ref.load()

    /** Appends [item]. */
    public fun add(item: T) {
        ref.update { it + item }
    }
}

/** Lock-free set readable from any thread, e.g. the native handles of a fake bridge that have an abort latched. */
public class ConcurrentSet<T> {
    private val ref = AtomicReference<Set<T>>(emptySet())

    /** Snapshot of the current members. */
    public val items: Set<T> get() = ref.load()

    /** Adds [item]. */
    public fun add(item: T) {
        ref.update { it + item }
    }

    /** Removes [item] (no-op when absent). */
    public fun remove(item: T) {
        ref.update { it - item }
    }

    /** Whether [item] is a member. */
    public operator fun contains(item: T): Boolean = item in ref.load()
}

/** Compare-and-set loop applying [transform] to the current value. */
public inline fun <T> AtomicReference<T>.update(transform: (T) -> T) {
    while (true) {
        val current = load()
        if (compareAndSet(current, transform(current))) return
    }
}
