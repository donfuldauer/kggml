package com.donfuldauer.kggml.core

import kotlin.concurrent.atomics.AtomicInt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest

class AbortGateTest {
    @Test
    fun firingWhileDisarmedReturnsFalseWithoutRunningTheAction() {
        val gate = AbortGate()
        var calls = 0
        assertFalse(gate.isArmed)
        assertFalse(gate.fire { calls++ })
        gate.disarm() // disarming a gate that was never armed is a no-op
        assertFalse(gate.fire { calls++ })
        assertEquals(0, calls)
    }

    @Test
    fun firesOnlyWhileArmed() {
        val gate = AbortGate()
        val fired = mutableListOf<Long>()
        assertFalse(gate.fire { fired += it })
        gate.arm(42L)
        assertTrue(gate.isArmed)
        assertTrue(gate.fire { fired += it })
        assertTrue(gate.fire { fired += it }) // firing does not disarm
        gate.disarm()
        assertFalse(gate.isArmed)
        assertFalse(gate.fire { fired += it })
        assertEquals(listOf(42L, 42L), fired)
    }

    @Test
    fun rearmingTargetsTheNewHandle() {
        val gate = AbortGate()
        val fired = mutableListOf<Long>()
        gate.arm(1L)
        gate.disarm()
        gate.arm(2L)
        gate.fire { fired += it }
        gate.arm(3L) // arming again replaces the handle
        gate.fire { fired += it }
        gate.disarm()
        assertEquals(listOf(2L, 3L), fired)
    }

    @Test
    fun aLateCancellationHandlerDoesNotAbortTheNextCall() {
        val gate = AbortGate()
        val fired = mutableListOf<Long>()
        val first = gate.arm(1L)
        assertTrue(gate.fire(first) { fired += it })
        gate.disarm()
        assertFalse(gate.fire(first) { fired += it }) // nothing is running
        val second = gate.arm(1L) // the next call on the same native context
        assertFalse(gate.fire(first) { fired += it }, "the first call's handler aborted the second call")
        assertEquals(listOf(1L), fired)
        assertTrue(gate.fire(second) { fired += it })
        gate.disarm()
        assertEquals(listOf(1L, 1L), fired)
    }

    @Test
    fun nullHandleCannotBeArmed() {
        val gate = AbortGate()
        assertFailsWith<IllegalArgumentException> { gate.arm(0L) }
        assertFalse(gate.isArmed)
        gate.arm(9L)
        assertFailsWith<IllegalArgumentException> { gate.arm(0L) }
        assertTrue(gate.isArmed) // the failed arm left the previous handle in place
    }

    @Test
    fun abortActionFailureLeavesTheGateConsistent() {
        val gate = AbortGate()
        gate.arm(7L)
        assertFailsWith<IllegalStateException> { gate.fire { error("boom") } }
        assertTrue(gate.isArmed)
        gate.disarm() // must not spin forever: the failed fire() has left
        assertFalse(gate.isArmed)
    }

    @Test
    fun disarmWaitsForAFireThatStillHoldsTheHandle() = runTest {
        val gate = AbortGate()
        val entered = AtomicInt(0)
        val release = AtomicInt(0)
        val abortFinished = AtomicInt(0)
        val disarmReturned = AtomicInt(0)
        val observed = AtomicInt(0)
        gate.arm(11L)

        val firer = launch(Dispatchers.Default) {
            gate.fire { handle ->
                observed.store(handle.toInt())
                entered.store(1)
                spinUntil { release.load() == 1 }
                abortFinished.store(1)
            }
        }
        spinUntil { entered.load() == 1 }

        val disarmer = launch(Dispatchers.Default) {
            gate.disarm()
            disarmReturned.store(1)
        }
        // disarm() has cleared the handle and now waits for the fire() above, which cannot leave until released.
        spinUntil { !gate.isArmed }
        assertEquals(0, disarmReturned.load())
        assertFalse(gate.fire { error("a fire() after disarm must not see the old handle") })
        assertEquals(0, disarmReturned.load())

        release.store(1)
        disarmer.join()
        firer.join()
        assertEquals(1, disarmReturned.load())
        assertEquals(1, abortFinished.load(), "disarm() returned before the in-flight abort action finished")
        assertEquals(11, observed.load())
    }

    /** Busy-waits in real time (not virtual test time) until [condition] holds; fails after [timeout]. */
    private fun spinUntil(timeout: Duration = 10.seconds, condition: () -> Boolean) {
        val deadline = TimeSource.Monotonic.markNow() + timeout
        while (!condition()) {
            check(deadline.hasNotPassedNow()) { "timed out after $timeout" }
        }
    }
}
