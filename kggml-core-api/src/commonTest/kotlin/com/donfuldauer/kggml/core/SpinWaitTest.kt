package com.donfuldauer.kggml.core

import kotlin.concurrent.atomics.AtomicInt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest

class SpinWaitTest {
    @Test
    fun returnsImmediatelyWhenTheConditionAlreadyHolds() {
        var calls = 0
        spinWaitUntil {
            calls++
            true
        }
        assertEquals(1, calls)
    }

    @Test
    fun keepsWaitingThroughTheHintedAndTheYieldingPhase() {
        val target = SPIN_ITERATIONS_BEFORE_YIELD * 3
        var calls = 0
        spinWaitUntil { ++calls > target }
        assertEquals(target + 1, calls)
    }

    @Test
    fun observesAnUpdateFromAnotherThread() = runTest {
        val flag = AtomicInt(0)
        val setter = launch(Dispatchers.Default) { flag.store(1) }
        spinWaitUntil { flag.load() == 1 }
        setter.join()
        assertEquals(1, flag.load())
    }

    @Test
    fun hintsAreCallableOnEveryPlatform() {
        spinWaitHint()
        yieldThread()
    }
}
