package com.donfuldauer.kggml.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

class MemoryPressureObserverTest {

    @Test
    fun startsAtNormal() {
        assertEquals(MemoryPressureLevel.NORMAL, ManualMemoryPressureObserver().currentLevel)
    }

    @Test
    fun emitUpdatesCurrentLevelAndNotifiesListenersInOrder() {
        val observer = ManualMemoryPressureObserver()
        val log = mutableListOf<String>()
        observer.addListener { log += "a:$it" }
        observer.addListener { log += "b:$it" }

        observer.emit(MemoryPressureLevel.MODERATE)
        observer.emit(MemoryPressureLevel.CRITICAL)

        assertEquals(MemoryPressureLevel.CRITICAL, observer.currentLevel)
        assertEquals(listOf("a:MODERATE", "b:MODERATE", "a:CRITICAL", "b:CRITICAL"), log)
    }

    @Test
    fun closingHandleUnregistersIdempotently() {
        val observer = ManualMemoryPressureObserver()
        val log = mutableListOf<MemoryPressureLevel>()
        val listener = MemoryPressureListener { log += it }
        val first = observer.addListener(listener)
        val second = observer.addListener(listener)

        observer.emit(MemoryPressureLevel.MODERATE)
        first.close()
        first.close()
        observer.emit(MemoryPressureLevel.CRITICAL)
        second.close()
        observer.emit(MemoryPressureLevel.NORMAL)

        assertEquals(
            listOf(MemoryPressureLevel.MODERATE, MemoryPressureLevel.MODERATE, MemoryPressureLevel.CRITICAL),
            log,
        )
    }

    @Test
    fun listenerMayUnregisterItselfDuringDispatch() {
        val observer = ManualMemoryPressureObserver()
        val log = mutableListOf<String>()
        lateinit var handle: AutoCloseable
        handle = observer.addListener {
            log += "self"
            handle.close()
        }
        observer.addListener { log += "other" }

        observer.emit(MemoryPressureLevel.CRITICAL)
        observer.emit(MemoryPressureLevel.CRITICAL)

        assertEquals(listOf("self", "other", "other"), log)
    }

    @Test
    fun throwingListenerDoesNotStopDeliveryAndFirstFailureIsRethrownAfterAll() {
        val observer = ManualMemoryPressureObserver()
        val log = mutableListOf<String>()
        observer.addListener { error("listener A failed") }
        observer.addListener { log += "b:$it" }
        observer.addListener { throw IllegalArgumentException("listener C failed") }
        observer.addListener { log += "d:$it" }

        val failure = assertFailsWith<IllegalStateException> { observer.emit(MemoryPressureLevel.CRITICAL) }

        assertEquals("listener A failed", failure.message)
        assertEquals(listOf("listener C failed"), failure.suppressedExceptions.map { it.message })
        assertEquals(listOf("b:CRITICAL", "d:CRITICAL"), log)
        assertEquals(MemoryPressureLevel.CRITICAL, observer.currentLevel)
    }

    @Test
    fun deliverReportsListenerFailuresWithoutThrowing() {
        val observer = ManualMemoryPressureObserver()
        val log = mutableListOf<MemoryPressureLevel>()
        assertNull(observer.deliver(MemoryPressureLevel.MODERATE))
        observer.addListener { error("boom") }
        observer.addListener { log += it }

        val failure = observer.deliver(MemoryPressureLevel.CRITICAL)

        assertEquals("boom", failure?.message)
        assertEquals(listOf(MemoryPressureLevel.CRITICAL), log)
    }
}
