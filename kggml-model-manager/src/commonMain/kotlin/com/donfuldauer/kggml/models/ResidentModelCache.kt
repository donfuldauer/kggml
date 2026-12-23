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
 * - One model instance registered under several keys is one resident model: it counts once towards the budget (with its
 *   largest estimate), a lease under any of its keys keeps it from being closed, and eviction drops all its keys at once.
 *
 * Resources are closed outside the internal lock, on the thread that triggered the eviction. Thread-safe.
 *
 * @param budgetBytes resident budget in bytes.
 */
public class ResidentModelCache(
    public val budgetBytes: Long = Long.MAX_VALUE,
) : AutoCloseable {
    private val lock = PlatformLock()
    private val entries = LinkedHashMap<String, ResidentEntry>()
    private var tick = 0L
    private var closed = false

    init {
        require(budgetBytes >= 0) { "budgetBytes must be >= 0" }
    }

    /** Keys currently resident, least recently used first. */
    public val keys: List<String> get() = lock.withLock { entries.values.sortedBy { it.tick }.map { it.key } }

    /** Sum of the estimated sizes of resident models, saturating at [Long.MAX_VALUE]. */
    public val residentBytes: Long get() = lock.withLock { residentBytesLocked() }

    /**
     * Sum of the resident estimates, saturating at [Long.MAX_VALUE] instead of overflowing. A model under several keys
     * counts once, with its largest estimate.
     */
    private fun residentBytesLocked(): Long {
        val models = distinctInstances(entries.values.map { it.resource })
        val sizes = models.map { model -> entries.holding(model).maxOf { it.sizeBytes } }
        return sizes.fold(0L) { sum, size -> if (sum > Long.MAX_VALUE - size) Long.MAX_VALUE else sum + size }
    }

    /**
     * Adds [resource] under [key] and returns a lease on it. A previous idle model under [key] is closed (unless
     * it is also resident under another key); if the previous one is leased, [put] fails. Then idle models are evicted
     * until the budget holds.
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
                if (old.resource !== resource && entries.holding(old.resource).isEmpty()) toClose += old.resource
            }
            val entry = ResidentEntry(key, resource, estimatedBytes, ++tick, leases = 1)
            entries[key] = entry
            toClose += distinctInstances(evictLocked(budgetBytes).map { it.resource })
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
     * key concurrently, the extra copy is closed (unless [loader] returned a resident instance itself) and the
     * resident one is returned. If [put] fails (the cache is closed, or another caller registered a model under [key]
     * that is in use), the loaded model is closed before the failure is rethrown, unless it is resident.
     */
    public suspend fun <T : AutoCloseable> getOrPut(key: String, estimatedBytes: Long, loader: suspend () -> T): ModelLease<T> {
        acquire<T>(key)?.let { return it }
        val loaded = loader()
        val existing = acquire<T>(key)
        if (existing != null) {
            try {
                // A loader that shares its result between callers returns a resident instance: it is no extra copy.
                if (loaded !== existing.resource) closeUnlessResident(loaded)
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
            runCatching { closeUnlessResident(loaded) }.onFailure { t.addSuppressed(it) }
            throw t
        }
        return closeDisplaced(lease, toClose)
    }

    /** Closes [loaded], which the cache did not take over, unless it already holds that instance under some key. */
    private fun closeUnlessResident(loaded: AutoCloseable) {
        if (lock.withLock { entries.holding(loaded).isEmpty() }) loaded.close()
    }

    /**
     * Closes idle models according to [level]: `NORMAL` enforces the budget, `MODERATE` trims to half the budget
     * (or half of what is resident if no budget is set), `CRITICAL` closes every idle model.
     *
     * @return the evicted keys.
     */
    @IgnorableReturnValue
    public fun evict(level: MemoryPressureLevel): List<String> {
        val evicted = ArrayList<ResidentEntry>()
        lock.withLock {
            val target = when (level) {
                MemoryPressureLevel.NORMAL -> budgetBytes
                MemoryPressureLevel.MODERATE ->
                    if (budgetBytes == Long.MAX_VALUE) residentBytesLocked() / 2 else budgetBytes / 2
                MemoryPressureLevel.CRITICAL -> 0L
            }
            evicted += evictLocked(target)
        }
        closeAll(distinctInstances(evicted.map { it.resource }))
        return evicted.map { it.key }
    }

    /**
     * Removes [key] and closes its idle model, unless the same instance is also resident under another key. Returns
     * `false` if [key] is absent or its model is leased (under any key).
     */
    public fun remove(key: String): Boolean {
        val toClose = lock.withLock {
            val resource = entries[key]?.resource ?: return@withLock null
            val holders = entries.holding(resource)
            if (holders.any { it.leases > 0 }) return@withLock null
            entries.remove(key)
            if (holders.size == 1) listOf(resource) else emptyList()
        } ?: return false
        closeAll(toClose)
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
            distinctInstances(entries.values.map { it.resource }).also { entries.clear() }
        } ?: return
        closeAll(all)
    }

    /**
     * Removes idle models, least recently used first, until at most [target] bytes are resident, and returns their
     * entries. A model under several keys goes as a whole, is as recent as its latest use under any of them, and stays
     * while one of them is leased.
     */
    private fun evictLocked(target: Long): List<ResidentEntry> {
        val out = ArrayList<ResidentEntry>()
        for (e in entries.values.sortedBy { it.tick }) {
            // Recomputed (saturating) after each eviction: subtracting from a saturated sum would undercount.
            if (residentBytesLocked() <= target) break
            val holders = entries.holding(e.resource)
            if (holders.any { it.leases > 0 || it.tick > e.tick }) continue
            holders.forEach { entries.remove(it.key) }
            out += holders
        }
        return out
    }

    private inner class Lease<T : AutoCloseable>(private val entry: ResidentEntry, override val resource: T) : ModelLease<T> {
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

/** One key of a [ResidentModelCache] and the model it holds. */
private class ResidentEntry(val key: String, val resource: AutoCloseable, val sizeBytes: Long, var tick: Long, var leases: Int)

/** Every entry holding [resource] (the same instance): one model may be registered under several keys. */
private fun Map<String, ResidentEntry>.holding(resource: AutoCloseable): List<ResidentEntry> =
    values.filter { it.resource === resource }

/** [resources] without repeated instances, compared by identity: a resource may define its own `equals`. */
private fun distinctInstances(resources: List<AutoCloseable>): List<AutoCloseable> =
    resources.filterIndexed { i, resource -> resources.indexOfFirst { it === resource } == i }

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
