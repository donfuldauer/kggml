package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.core.MemoryPressureLevel
import com.donfuldauer.kggml.core.MemoryPressureListener
import com.donfuldauer.kggml.core.MemoryPressureObserver

/**
 * A borrowed resident model. While at least one lease is open the model is never evicted. Closing a lease twice is a
 * no-op.
 */
public interface ModelLease<out T : AutoCloseable> : AutoCloseable {
    /** Cache key. */
    public val key: String

    /** The loaded model (an engine, for example). */
    public val resource: T
}

/**
 * In-memory cache of loaded models (engines or other [AutoCloseable] resources) with a RAM budget and OS low-memory
 * eviction.
 *
 * - [put] / [getOrPut] register a model with its estimated resident size (for example
 *   [ModelHeaderInfo.estimatedPeakRam]); the least recently used *idle* models are closed when the budget is exceeded.
 * - [attachTo] subscribes to a [MemoryPressureObserver] (Android `AndroidMemoryPressureObserver`, iOS
 *   `IosMemoryPressureObserver`, or `ManualMemoryPressureObserver` on desktop):
 *   [MemoryPressureLevel.MODERATE] closes idle models until at most half the budget is resident,
 *   [MemoryPressureLevel.CRITICAL] closes every idle model.
 * - Leased (in-use) models are never closed by eviction.
 *
 * Resources are closed outside the internal lock, on the thread that triggered the eviction. Thread-safe.
 *
 * @param budgetBytes resident budget in bytes.
 */
public class ResidentModelCache(
    public val budgetBytes: Long = Long.MAX_VALUE,
) : AutoCloseable {
    private class Entry(val key: String, val resource: AutoCloseable, val sizeBytes: Long, var tick: Long, var leases: Int)

    private val lock = PlatformLock()
    private val entries = LinkedHashMap<String, Entry>()
    private var tick = 0L
    private var closed = false

    init {
        require(budgetBytes >= 0) { "budgetBytes must be >= 0" }
    }

    /** Keys currently resident, least recently used first. */
    public val keys: List<String> get() = lock.withLock { entries.values.sortedBy { it.tick }.map { it.key } }

    /** Sum of the estimated sizes of resident models, saturating at [Long.MAX_VALUE]. */
    public val residentBytes: Long get() = lock.withLock { residentBytesLocked() }

    /** Sum of the resident estimates, saturating at [Long.MAX_VALUE] instead of overflowing. */
    private fun residentBytesLocked(): Long = entries.values.fold(0L) { sum, e ->
        if (sum > Long.MAX_VALUE - e.sizeBytes) Long.MAX_VALUE else sum + e.sizeBytes
    }

    /**
     * Adds [resource] under [key] and returns a lease on it. A previous idle model under [key] is closed; if the
     * previous one is leased, [put] fails. Then idle models are evicted until the budget holds.
     *
     * If closing a displaced or evicted model throws, [resource] stays resident but unleased (evictable like any idle
     * model) and the failure is rethrown, after every other displaced model was closed.
     */
    public fun <T : AutoCloseable> put(key: String, estimatedBytes: Long, resource: T): ModelLease<T> {
        val (lease, toClose) = insert(key, estimatedBytes, resource)
        return closeDisplaced(lease, toClose)
    }

    /**
     * Registers [resource] under [key] and leases it; returns the lease and the models it displaced, which the caller
     * closes outside the lock. Throws, owning nothing, when the cache is closed or [key] is in use.
     */
    private fun <T : AutoCloseable> insert(key: String, estimatedBytes: Long, resource: T): Pair<Lease<T>, List<AutoCloseable>> {
        require(estimatedBytes >= 0) { "estimatedBytes must be >= 0" }
        val toClose = ArrayList<AutoCloseable>()
        val lease = lock.withLock {
            check(!closed) { "ResidentModelCache is closed" }
            entries[key]?.let { old ->
                check(old.leases == 0) { "model '$key' is in use" }
                entries.remove(key)
                if (old.resource !== resource) toClose += old.resource
            }
            val entry = Entry(key, resource, estimatedBytes, ++tick, leases = 1)
            entries[key] = entry
            toClose += evictLocked(budgetBytes)
            Lease(entry, resource)
        }
        return lease to toClose
    }

    /** Closes the models [lease]'s insertion displaced; on failure releases [lease] (never returned) and rethrows. */
    private fun <T : AutoCloseable> closeDisplaced(lease: Lease<T>, toClose: List<AutoCloseable>): ModelLease<T> {
        try {
            closeAll(toClose)
        } catch (t: Throwable) {
            // The caller never receives the lease: release it, or the new entry could never be evicted.
            lease.close()
            throw t
        }
        return lease
    }

    /** Leases the model under [key], or returns `null` if it is not resident. */
    public fun <T : AutoCloseable> acquire(key: String): ModelLease<T>? = lock.withLock {
        val entry = entries[key] ?: return@withLock null
        entry.leases++
        entry.tick = ++tick
        @Suppress("UNCHECKED_CAST")
        Lease(entry, entry.resource as T)
    }

    /**
     * Leases the model under [key], loading it with [loader] if it is not resident. If another caller loaded the same
     * key concurrently, the extra copy is closed (unless [loader] returned the resident instance itself) and the
     * resident one is returned. If [put] fails (the cache is closed, or another caller registered a model under [key]
     * that is in use), the loaded model is closed before the failure is rethrown, unless it became resident.
     */
    public suspend fun <T : AutoCloseable> getOrPut(key: String, estimatedBytes: Long, loader: suspend () -> T): ModelLease<T> {
        acquire<T>(key)?.let { return it }
        val loaded = loader()
        val existing = acquire<T>(key)
        if (existing != null) {
            try {
                // A loader that shares its result between callers returns the resident instance: it is no extra copy.
                if (loaded !== existing.resource) loaded.close()
            } catch (t: Throwable) {
                // The caller never receives the lease: release it, or the resident model could never be evicted.
                existing.close()
                throw t
            }
            return existing
        }
        // Closed here only while nothing else owns it: once inserted, the cache owns (and eventually closes) it, even
        // when closing a displaced model fails afterwards (#387).
        val (lease, toClose) = try {
            insert(key, estimatedBytes, loaded)
        } catch (t: Throwable) {
            runCatching { loaded.close() }.onFailure { t.addSuppressed(it) }
            throw t
        }
        return closeDisplaced(lease, toClose)
    }

    /**
     * Closes idle models according to [level]: `NORMAL` enforces the budget, `MODERATE` trims to half the budget
     * (or half of what is resident if no budget is set), `CRITICAL` closes every idle model.
     *
     * @return the evicted keys.
     */
    @IgnorableReturnValue
    public fun evict(level: MemoryPressureLevel): List<String> {
        val evicted = ArrayList<Entry>()
        lock.withLock {
            val target = when (level) {
                MemoryPressureLevel.NORMAL -> budgetBytes
                MemoryPressureLevel.MODERATE ->
                    if (budgetBytes == Long.MAX_VALUE) residentBytesLocked() / 2 else budgetBytes / 2
                MemoryPressureLevel.CRITICAL -> 0L
            }
            evicted += evictEntriesLocked(target)
        }
        closeAll(evicted.map { it.resource })
        return evicted.map { it.key }
    }

    /** Closes the idle model under [key]. Returns `false` if it is absent or leased. */
    public fun remove(key: String): Boolean {
        val entry = lock.withLock {
            val e = entries[key] ?: return@withLock null
            if (e.leases > 0) return@withLock null
            entries.remove(key)
        } ?: return false
        entry.resource.close()
        return true
    }

    /** Evicts on every signal from [observer]. Close the returned handle to unsubscribe. */
    public fun attachTo(observer: MemoryPressureObserver): AutoCloseable =
        observer.addListener(MemoryPressureListener { level -> if (level != MemoryPressureLevel.NORMAL) evict(level) })

    /** Closes every resident model, leased or not. Idempotent; the cache cannot be used afterwards. */
    override fun close() {
        val all = lock.withLock {
            if (closed) return@withLock null
            closed = true
            entries.values.map { it.resource }.also { entries.clear() }
        } ?: return
        closeAll(all)
    }

    private fun evictLocked(target: Long): List<AutoCloseable> = evictEntriesLocked(target).map { it.resource }

    private fun evictEntriesLocked(target: Long): List<Entry> {
        val out = ArrayList<Entry>()
        for (e in entries.values.sortedBy { it.tick }) {
            // Recomputed (saturating) after each eviction: subtracting from a saturated sum would undercount.
            if (residentBytesLocked() <= target) break
            if (e.leases > 0) continue
            entries.remove(e.key)
            out += e
        }
        return out
    }

    private inner class Lease<T : AutoCloseable>(private val entry: Entry, override val resource: T) : ModelLease<T> {
        private var released = false
        override val key: String get() = entry.key

        override fun close() {
            lock.withLock {
                if (released) return@withLock
                released = true
                if (entries[entry.key] === entry) {
                    entry.leases--
                    entry.tick = ++tick
                }
            }
        }
    }
}

/** Closes every resource, even after one failed; rethrows the first failure with the later ones suppressed. */
private fun closeAll(resources: List<AutoCloseable>) {
    var first: Throwable? = null
    for (r in resources) {
        runCatching { r.close() }.onFailure { t ->
            val earlier = first
            if (earlier == null) first = t else earlier.addSuppressed(t)
        }
    }
    first?.let { throw it }
}
