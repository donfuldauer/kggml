package com.donfuldauer.kggml.core

import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.coroutines.CoroutineContext
import kotlin.coroutines.EmptyCoroutineContext
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.DelicateCoroutinesApi
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Runnable
import kotlinx.coroutines.newSingleThreadContext

internal actual fun newDedicatedThreadDispatcher(name: String): CoroutineDispatcher = DedicatedThreadDispatcher(name)

/**
 * `newSingleThreadContext` with a [close] that returns at once, as on the JVM.
 *
 * On Kotlin/Native, closing a `newSingleThreadContext` waits until its thread has run everything queued and ended
 * (it has to join the worker, or its pthread leaks). Called directly, that blocks the closing thread for as long as
 * the running task takes, and deadlocks when the closing thread is the dispatcher's own (#534). Here the join runs on
 * [Dispatchers.Default], and only once the dedicated thread has worked through its queue, so it waits just for the
 * thread to end.
 */
@OptIn(DelicateCoroutinesApi::class, ExperimentalCoroutinesApi::class)
private class DedicatedThreadDispatcher(private val name: String) : CoroutineDispatcher(), AutoCloseable {
    private val thread = newSingleThreadContext(name)
    private val closed = AtomicBoolean(false)

    override fun dispatch(context: CoroutineContext, block: Runnable) {
        // A dispatch racing with close() may still pass; [thread] then runs it before it ends, or rejects it itself.
        check(!closed.load()) { "Dispatcher $name was closed, attempted to schedule: $block" }
        thread.dispatch(context, block)
    }

    override fun close() {
        if (!closed.compareAndSet(expectedValue = false, newValue = true)) return
        val join = Runnable { thread.close() }
        thread.dispatch(EmptyCoroutineContext, Runnable { Dispatchers.Default.dispatch(EmptyCoroutineContext, join) })
    }

    override fun toString(): String = "DedicatedThreadDispatcher($name)"
}
