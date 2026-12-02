package com.donfuldauer.kggml.models

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.yield

class PlatformLockTest {
    @Test
    fun contendedSectionsAreMutuallyExclusive() = runTest {
        val lock = PlatformLock()
        val workers = 8
        val iterations = 5_000
        var counter = 0 // deliberately unsynchronized: only the lock protects it
        var inside = 0
        var maxInside = 0
        withContext(Dispatchers.Default) {
            repeat(workers) {
                launch {
                    repeat(iterations) { i ->
                        lock.withLock {
                            inside++
                            if (inside > maxInside) maxInside = inside
                            counter++
                            inside--
                        }
                        if (i % 512 == 0) yield()
                    }
                }
            }
        }
        assertEquals(workers * iterations, counter)
        assertEquals(1, maxInside, "never more than one thread inside the critical section")
    }

    @Test
    fun lockIsReleasedWhenTheBlockThrows() = runTest {
        val lock = PlatformLock()
        assertFailsWith<IllegalStateException> { lock.withLock { error("boom") } }
        assertEquals(1, lock.withLock { 1 }, "the lock can be taken again")
        // Another thread can take it too (a lock leaked by the throw would hang this, not just fail it).
        assertEquals(2, withContext(Dispatchers.Default) { lock.withLock { 2 } })
    }

    @Test
    fun withLockReturnsTheBlockResult() {
        val lock = PlatformLock()
        assertEquals("value", lock.withLock { "value" })
    }
}
