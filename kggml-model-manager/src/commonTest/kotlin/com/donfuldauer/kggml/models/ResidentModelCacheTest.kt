package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.core.MemoryPressureLevel
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.async
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest

class ResidentModelCacheTest {
    private class FakeModel(val name: String) : AutoCloseable {
        var closeCount = 0
        override fun close() {
            closeCount++
        }
    }

    @Test
    fun budgetEvictsLeastRecentlyUsedIdleModels() {
        val cache = ResidentModelCache(budgetBytes = 100)
        val a = FakeModel("a")
        val b = FakeModel("b")
        val c = FakeModel("c")
        cache.put("a", 40, a).close()
        cache.put("b", 40, b).close()
        cache.acquire<FakeModel>("a")!!.close() // a is now more recent than b
        cache.put("c", 40, c).close()
        assertEquals(1, b.closeCount)
        assertEquals(0, a.closeCount)
        assertEquals(listOf("a", "c"), cache.keys)
        assertEquals(80L, cache.residentBytes)
    }

    @Test
    fun leasedModelsAreNeverEvicted() {
        val cache = ResidentModelCache(budgetBytes = 50)
        val a = FakeModel("a")
        val lease = cache.put("a", 40, a)
        val b = FakeModel("b")
        cache.put("b", 40, b).close()
        assertEquals(0, b.closeCount, "a model is leased while it is being put")
        assertEquals(listOf("b"), cache.evict(MemoryPressureLevel.NORMAL), "a is leased, so only b goes")
        assertEquals(emptyList(), cache.evict(MemoryPressureLevel.CRITICAL))
        assertEquals(0, a.closeCount)
        lease.close()
        lease.close()
        assertEquals(listOf("a"), cache.evict(MemoryPressureLevel.CRITICAL))
        assertEquals(1, a.closeCount)
        assertNull(cache.acquire<FakeModel>("a"))
    }

    @Test
    fun memoryPressureLevels() {
        val observer = ManualMemoryPressureObserver()
        val cache = ResidentModelCache(budgetBytes = 100)
        val models = (1..4).map { FakeModel("m$it") }
        models.forEach { cache.put(it.name, 25, it).close() }
        val subscription = cache.attachTo(observer)
        observer.emit(MemoryPressureLevel.NORMAL)
        assertEquals(4, cache.keys.size)
        observer.emit(MemoryPressureLevel.MODERATE)
        assertEquals(listOf("m3", "m4"), cache.keys, "trimmed to half the budget, LRU first")
        observer.emit(MemoryPressureLevel.CRITICAL)
        assertTrue(cache.keys.isEmpty())
        assertTrue(models.all { it.closeCount == 1 })
        subscription.close()
        val late = FakeModel("late")
        cache.put("late", 10, late).close()
        observer.emit(MemoryPressureLevel.CRITICAL)
        assertEquals(listOf("late"), cache.keys, "unsubscribed")
    }

    @Test
    fun moderateWithoutBudgetHalvesResidentBytes() {
        val cache = ResidentModelCache()
        (1..4).forEach { cache.put("m$it", 10, FakeModel("m$it")).close() }
        assertEquals(listOf("m1", "m2"), cache.evict(MemoryPressureLevel.MODERATE))
        assertEquals(20L, cache.residentBytes)
    }

    @Test
    fun getOrPutLoadsOnceAndReuses() = runTest {
        val cache = ResidentModelCache()
        var loads = 0
        val first = cache.getOrPut("k", 1) {
            loads++
            FakeModel("k")
        }
        val second = cache.getOrPut("k", 1) {
            loads++
            FakeModel("k2")
        }
        assertSame(first.resource, second.resource)
        assertEquals(1, loads)
        assertEquals("k", first.key)
        first.close()
        second.close()
        // Resident: the loader is not called.
        val dup = FakeModel("dup")
        val resident = cache.getOrPut("k", 1) { dup }
        assertEquals(0, dup.closeCount)
        resident.close()
    }

    @Test
    fun putReplacesIdleAndRejectsLeased() {
        val cache = ResidentModelCache()
        val a = FakeModel("a")
        cache.put("k", 1, a).close()
        val a2 = FakeModel("a2")
        val lease = cache.put("k", 1, a2)
        assertEquals(1, a.closeCount)
        assertFailsWith<IllegalStateException> { cache.put("k", 1, FakeModel("x")) }
        assertFalse(cache.remove("k"))
        lease.close()
        assertTrue(cache.remove("k"))
        assertFalse(cache.remove("k"))
        assertEquals(1, a2.closeCount)
        assertFailsWith<IllegalArgumentException> { cache.put("n", -1, FakeModel("n")) }
        assertFailsWith<IllegalArgumentException> { ResidentModelCache(-1) }
    }

    @Test
    fun closeClosesEverythingOnce() {
        val cache = ResidentModelCache()
        val a = FakeModel("a")
        val b = FakeModel("b")
        val lease = cache.put("a", 1, a)
        cache.put("b", 1, b).close()
        cache.close()
        cache.close()
        lease.close()
        assertEquals(1, a.closeCount)
        assertEquals(1, b.closeCount)
        assertFailsWith<IllegalStateException> { cache.put("c", 1, FakeModel("c")) }
    }

    @Test
    fun closeFailuresArePropagatedAfterClosingAll() {
        val cache = ResidentModelCache()
        val ok = FakeModel("ok")
        cache.put("bad", 1, AutoCloseable { throw IllegalStateException("boom") }).close()
        cache.put("ok", 1, ok).close()
        assertFailsWith<IllegalStateException> { cache.evict(MemoryPressureLevel.CRITICAL) }
        assertEquals(1, ok.closeCount)
        assertTrue(cache.keys.isEmpty())
    }

    @Test
    fun getOrPutClosesItsCopyWhenAnotherCallerLoadedTheKeyFirst() = runTest {
        val cache = ResidentModelCache()
        val winner = FakeModel("winner")
        val loser = FakeModel("loser")
        val lease = cache.getOrPut("k", 1) {
            // Another caller finishes loading the same key while this loader is running.
            cache.put("k", 1, winner).close()
            loser
        }
        assertSame(winner, lease.resource)
        assertEquals(1, loser.closeCount)
        assertEquals(0, winner.closeCount)
        assertEquals(listOf("k"), cache.keys)
        assertFalse(cache.remove("k"), "the returned lease is held")
        lease.close()
        assertTrue(cache.remove("k"))
    }

    @Test
    fun rePuttingTheSameResourceDoesNotCloseIt() {
        val cache = ResidentModelCache()
        val a = FakeModel("a")
        cache.put("k", 10, a).close()
        cache.put("k", 20, a).close()
        assertEquals(0, a.closeCount)
        assertEquals(20L, cache.residentBytes, "the new size estimate replaces the old one")
    }

    @Test
    fun laterCloseFailuresAreSuppressedIntoTheFirst() {
        val cache = ResidentModelCache()
        val first = IllegalStateException("first")
        val second = IllegalArgumentException("second")
        val ok = FakeModel("ok")
        cache.put("a", 1, AutoCloseable { throw first }).close()
        cache.put("b", 1, ok).close()
        cache.put("c", 1, AutoCloseable { throw second }).close()
        val thrown = assertFailsWith<IllegalStateException> { cache.close() }
        assertSame(first, thrown)
        assertEquals(listOf<Throwable>(second), thrown.suppressedExceptions)
        assertEquals(1, ok.closeCount)
    }

    private class ThrowingModel : AutoCloseable {
        var closeCount = 0
        override fun close() {
            closeCount++
            error("close failed")
        }
    }

    @Test
    fun putReleasesItsLeaseWhenClosingAnEvictedModelThrows() {
        val cache = ResidentModelCache(budgetBytes = 10)
        cache.put("a", 10, ThrowingModel()).close()
        val b = FakeModel("b")

        assertFailsWith<IllegalStateException> { cache.put("b", 10, b) }

        // b stayed resident but idle: it can be leased, released and evicted like any other model.
        assertEquals(listOf("b"), cache.keys)
        cache.acquire<FakeModel>("b")!!.close()
        assertEquals(listOf("b"), cache.evict(MemoryPressureLevel.CRITICAL))
        assertEquals(1, b.closeCount)
    }

    @Test
    fun putReleasesItsLeaseWhenClosingTheReplacedModelThrows() {
        val cache = ResidentModelCache()
        cache.put("a", 10, ThrowingModel()).close()
        val replacement = FakeModel("a2")

        assertFailsWith<IllegalStateException> { cache.put("a", 10, replacement) }

        assertTrue(cache.remove("a"))
        assertEquals(1, replacement.closeCount)
    }

    @Test
    fun getOrPutClosesTheLoadedModelWhenTheCacheIsClosed() = runTest {
        val cache = ResidentModelCache()
        cache.close()
        val loaded = FakeModel("a")

        assertFailsWith<IllegalStateException> { cache.getOrPut("a", 10) { loaded } }

        assertEquals(1, loaded.closeCount)
    }

    @Test
    fun getOrPutKeepsTheLoadedModelWhenItBecameResidentBeforeAnEvictionFailed() = runTest {
        val cache = ResidentModelCache(budgetBytes = 10)
        cache.put("old", 10, ThrowingModel()).close()
        val loaded = FakeModel("a")

        assertFailsWith<IllegalStateException> { cache.getOrPut("a", 10) { loaded } }

        assertEquals(0, loaded.closeCount)
        assertEquals(listOf("a"), cache.keys)
        cache.close()
        assertEquals(1, loaded.closeCount)
    }

    @Test
    fun hugeEstimatesSaturateInsteadOfOverflowingTheBudget() {
        val cache = ResidentModelCache(budgetBytes = 100)
        val a = FakeModel("a")
        val b = FakeModel("b")
        cache.put("a", Long.MAX_VALUE / 2 + 1, a).close()
        cache.put("b", Long.MAX_VALUE / 2 + 1, b).close()
        assertEquals(1, a.closeCount, "a must be evicted: the two estimates exceed the 100-byte budget")
        assertEquals(listOf("b"), cache.keys)
        assertEquals(Long.MAX_VALUE / 2 + 1, cache.residentBytes)
    }

    @Test
    fun residentBytesSaturatesAtLongMaxValue() {
        val cache = ResidentModelCache()
        cache.put("a", Long.MAX_VALUE, FakeModel("a")).close()
        cache.put("b", Long.MAX_VALUE, FakeModel("b")).close()
        assertEquals(Long.MAX_VALUE, cache.residentBytes)
    }

    @Test
    fun getOrPutReturnsItsLeaseWhenClosingTheDuplicateFails() = runTest {
        val cache = ResidentModelCache()
        val resident = FakeModel("resident")
        val failure = assertFailsWith<IllegalStateException> {
            cache.getOrPut<AutoCloseable>("k", 1) {
                cache.put("k", 1, resident).close() // another caller loads the same key meanwhile
                AutoCloseable { error("close failed") }
            }
        }
        assertEquals("close failed", failure.message)
        assertTrue(cache.remove("k"), "no caller holds a lease")
        assertEquals(1, resident.closeCount)
    }

    @Test
    fun getOrPutKeepsTheResidentModelWhenTheLoaderReturnsThatInstance() = runTest {
        val cache = ResidentModelCache()
        val shared = CompletableDeferred<FakeModel>() // one memoized load, awaited by both callers
        val first = async { cache.getOrPut("k", 1) { shared.await() } }
        val second = async { cache.getOrPut("k", 1) { shared.await() } }
        runCurrent()
        val model = FakeModel("shared")
        shared.complete(model)
        val leases = listOf(first.await(), second.await())
        leases.forEach { assertSame(model, it.resource) }
        assertEquals(0, model.closeCount, "the model is leased")
        leases.forEach { it.close() }
        cache.close()
        assertEquals(1, model.closeCount)
    }

    @Test
    fun anInstanceUnderTwoKeysIsNotClosedWhileOneOfThemIsLeased() = runTest {
        for (insert in listOf<suspend (ResidentModelCache, String, Long, FakeModel) -> ModelLease<FakeModel>>(
            { cache, key, bytes, model -> cache.put(key, bytes, model) },
            { cache, key, bytes, model -> cache.getOrPut(key, bytes) { model } },
        )) {
            val cache = ResidentModelCache(budgetBytes = 100)
            val model = FakeModel("shared")
            insert(cache, "a", 80, model).close()
            val lease = insert(cache, "b", 90, model)
            assertEquals(0, model.closeCount, "leased under b")
            assertEquals(90L, cache.residentBytes, "one model, resident once")
            assertEquals(emptyList(), cache.evict(MemoryPressureLevel.CRITICAL))
            assertFalse(cache.remove("a"), "the model is leased")
            assertEquals(0, model.closeCount)
            lease.close()
            assertEquals(listOf("a", "b"), cache.evict(MemoryPressureLevel.CRITICAL))
            assertEquals(1, model.closeCount, "closed once")
        }
    }

    @Test
    fun removingOrReplacingOneKeyOfAnInstanceKeepsItForTheOther() {
        val cache = ResidentModelCache()
        val model = FakeModel("shared")
        for (key in listOf("a", "b", "c")) cache.put(key, 1, model).close()
        assertTrue(cache.remove("a"))
        cache.put("b", 1, FakeModel("other")).close()
        assertEquals(0, model.closeCount, "still resident under c")
        assertSame(model, cache.acquire<FakeModel>("c")!!.also { it.close() }.resource)
        assertTrue(cache.remove("c"))
        assertEquals(1, model.closeCount)
    }

    @Test
    fun anInstanceUnderTwoKeysIsAsRecentAsItsLatestUse() {
        val cache = ResidentModelCache(budgetBytes = 100)
        val shared = FakeModel("shared")
        val other = FakeModel("other")
        cache.put("a", 40, shared).close()
        cache.put("other", 40, other).close()
        cache.put("b", 40, shared).close()
        cache.put("c", 40, FakeModel("c")).close()
        assertEquals(1, other.closeCount)
        assertEquals(0, shared.closeCount)
        assertEquals(listOf("a", "b", "c"), cache.keys)
    }

    @Test
    fun getOrPutDoesNotCloseAnInstanceResidentUnderAnotherKey() = runTest {
        val cache = ResidentModelCache()
        val shared = FakeModel("shared")
        val sharedLease = cache.put("a", 1, shared)
        // Another caller registers a model under "b" while the loader runs, and the loader returns a's instance.
        val lease = cache.getOrPut("b", 1) {
            cache.put("b", 1, FakeModel("b")).close()
            shared
        }
        assertEquals("b", lease.resource.name)
        assertEquals(0, shared.closeCount)
        assertFailsWith<IllegalArgumentException> { cache.getOrPut("c", -1) { shared } }
        assertEquals(0, shared.closeCount, "the insertion failed, but a still holds the model")
        sharedLease.close()
        lease.close()
    }

    @Test
    fun closeClosesAnInstanceUnderTwoKeysOnce() {
        val cache = ResidentModelCache()
        val model = FakeModel("shared")
        cache.put("a", 1, model).close()
        cache.put("b", 1, model).close()
        cache.close()
        assertEquals(1, model.closeCount)
    }
}
