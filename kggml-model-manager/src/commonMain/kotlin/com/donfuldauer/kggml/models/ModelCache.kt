package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/**
 * One model file in a [ModelCache].
 *
 * @property fileName the file name inside [ModelCache.directory].
 * @property path the full path of the file.
 * @property sizeBytes the file size in bytes.
 * @property lastAccessMillis the later of the last [ModelCache.touch] and the file's modification time.
 * @property pinned whether the file is pinned (in use) and therefore never evicted.
 */
public data class ModelCacheEntry(
    val fileName: String,
    val path: String,
    val sizeBytes: Long,
    val lastAccessMillis: Long,
    val pinned: Boolean,
)

/**
 * On-disk model cache: a directory of downloaded model files with a size budget and least-recently-used eviction.
 *
 * Files are addressed by plain file names (no directories). In-progress downloads (`*.part`) and metadata sidecars
 * (`*.kggml.json`, [METADATA_SUFFIX]) are ignored by the listing and the size accounting; a model's sidecar is deleted
 * with the model. Pinned files (models currently loaded by an engine) are never evicted.
 *
 * @param directory cache directory; created on first use.
 * @param maxBytes disk budget enforced by [trimToSize] and after [touch].
 * @param clock epoch-millisecond clock (injectable for tests).
 */
public class ModelCache(
    public val directory: String,
    internal val fileSystem: ModelFileSystem = defaultModelFileSystem(),
    public val maxBytes: Long = Long.MAX_VALUE,
    private val clock: () -> Long = { currentTimeMillis() },
) {
    private val lock = PlatformLock()
    private val lastAccess = HashMap<String, Access>()
    private val pins = HashMap<String, Int>()

    init {
        require(maxBytes >= 0) { "maxBytes must be >= 0" }
    }

    /**
     * Path for [fileName] inside the cache (the file may not exist yet; use it as a download destination).
     *
     * @throws IllegalArgumentException if [fileName] is not a valid cache file name: it is blank, contains a separator,
     *   is `.` / `..`, or ends with [METADATA_SUFFIX] (reserved for sidecars) or `.part` (reserved for in-progress
     *   downloads, which the listing ignores and [clearPartialDownloads] deletes).
     */
    public fun pathFor(fileName: String): String {
        requireValidName(fileName)
        fileSystem.createDirectories(directory)
        return joinPath(directory, fileName)
    }

    /**
     * A download request whose destination is [fileName] in this cache. [url] must be `https://` unless
     * [allowInsecureHttp] is set ([DownloadRequest.allowInsecureHttp]).
     */
    public fun downloadRequest(
        url: String,
        fileName: String,
        expectedSha256: String? = null,
        expectedSizeBytes: Long? = null,
        @IntroducedAt("0.4.0") allowInsecureHttp: Boolean = false,
    ): DownloadRequest = DownloadRequest(
        url = url,
        destination = pathFor(fileName),
        expectedSha256 = expectedSha256,
        expectedSizeBytes = expectedSizeBytes,
        allowInsecureHttp = allowInsecureHttp,
    )

    /** Whether a complete [fileName] is cached; always `false` for a name [pathFor] rejects. */
    public fun contains(fileName: String): Boolean = isValidName(fileName) && fileSystem.size(joinPath(directory, fileName)) >= 0

    /** Complete cached files, least recently used first. */
    public fun entries(): List<ModelCacheEntry> {
        val names = fileSystem.list(directory).filterNot { it.endsWith(DownloadRequest.PARTIAL_SUFFIX) || it.endsWith(METADATA_SUFFIX) }
        return lock.withLock {
            names.mapNotNull { name ->
                val path = joinPath(directory, name)
                val size = fileSystem.size(path)
                if (size < 0) return@mapNotNull null
                // A file replaced (downloaded again) after its last touch counts as used when it was written; an
                // unchanged modification time (even one in the future) never overrides the touch.
                val modified = fileSystem.lastModifiedMillis(path)
                val access = when (val a = lastAccess[name]) {
                    null -> modified
                    else -> if (modified == a.modifiedAtTouch) a.atMillis else maxOf(a.atMillis, modified)
                }
                ModelCacheEntry(name, path, size, access, (pins[name] ?: 0) > 0)
            }
        }.sortedWith(compareBy<ModelCacheEntry> { it.lastAccessMillis }.thenBy { it.fileName })
    }

    /** Total bytes of complete cached files. */
    public fun totalBytes(): Long = entries().sumOf { it.sizeBytes }

    /**
     * Marks [fileName] as used now, then enforces [maxBytes].
     *
     * @throws IllegalArgumentException if [fileName] is not a valid cache file name ([pathFor]).
     */
    public fun touch(fileName: String) {
        requireValidName(fileName)
        lock.withLock { lastAccess[fileName] = Access(clock(), fileSystem.lastModifiedMillis(joinPath(directory, fileName))) }
        trimToSize()
    }

    /**
     * Pins [fileName] so it is never evicted while the returned handle is open (for example while an engine has it
     * loaded). Pins nest; closing a handle twice is a no-op.
     *
     * @throws IllegalArgumentException if [fileName] is not a valid cache file name ([pathFor]).
     */
    public fun pin(fileName: String): AutoCloseable {
        requireValidName(fileName)
        lock.withLock {
            pins[fileName] = (pins[fileName] ?: 0) + 1
            lastAccess[fileName] = Access(clock(), fileSystem.lastModifiedMillis(joinPath(directory, fileName)))
        }
        var closed = false
        return AutoCloseable {
            lock.withLock {
                if (!closed) {
                    closed = true
                    val n = (pins[fileName] ?: 1) - 1
                    if (n <= 0) pins.remove(fileName) else pins[fileName] = n
                }
            }
        }
    }

    /**
     * Deletes least-recently-used, unpinned files until the cache holds at most [targetBytes].
     *
     * @return the evicted file names, in eviction order.
     */
    @IgnorableReturnValue
    public fun trimToSize(targetBytes: Long = maxBytes): List<String> {
        require(targetBytes >= 0) { "targetBytes must be >= 0" }
        val all = entries()
        var total = all.sumOf { it.sizeBytes }
        val evicted = ArrayList<String>()
        for (entry in all) {
            if (total <= targetBytes) break
            val deleted = if (entry.pinned) null else deleteUnpinned(entry.fileName, keepMetadataOnFailure = true)
            when {
                deleted == null -> continue
                deleted -> evicted += entry.fileName
                // Undeletable: it still counts. A file that is gone was deleted by someone else (a concurrent trim).
                fileSystem.exists(entry.path) -> continue
            }
            total -= entry.sizeBytes
        }
        return evicted
    }

    /**
     * Deletes [fileName] (and its metadata sidecar) unless it is pinned. Returns whether the file was deleted.
     *
     * @throws IllegalArgumentException if [fileName] is not a valid cache file name ([pathFor]), so a name such as
     *   `../model.bin` can never delete a file outside [directory].
     */
    public fun remove(fileName: String): Boolean {
        requireValidName(fileName)
        return deleteUnpinned(fileName, keepMetadataOnFailure = false) == true
    }

    /**
     * Deletes abandoned `*.part` files (for example after the user cancels a download for good) and metadata sidecars
     * ([METADATA_SUFFIX]) whose model file no longer exists. Files of a model that a [ModelDownloader] of this process
     * is downloading into this cache are kept. Returns the deleted file names.
     */
    public fun clearPartialDownloads(): List<String> = fileSystem.list(directory).filter { name ->
        val path = joinPath(directory, name)
        when {
            name.endsWith(DownloadRequest.PARTIAL_SUFFIX) ->
                DestinationLocks.ifIdle(path.removeSuffix(DownloadRequest.PARTIAL_SUFFIX)) { fileSystem.delete(path) } == true
            name.endsWith(METADATA_SUFFIX) -> {
                val model = path.removeSuffix(METADATA_SUFFIX)
                DestinationLocks.ifIdle(model) { !fileSystem.exists(model) && fileSystem.delete(path) } == true
            }
            else -> false
        }
    }

    /** A use of a file at [atMillis], when its modification time was [modifiedAtTouch]. */
    private class Access(val atMillis: Long, val modifiedAtTouch: Long)

    /**
     * Deletes [fileName] and its metadata sidecar if it is not pinned, checking the pin and deleting under the lock,
     * so a [pin] taken after the check can never see its file or sidecar deleted (#387). Returns `null` when pinned
     * (nothing deleted), otherwise whether the file was deleted. A file that could not be deleted keeps its access
     * time, and its sidecar too when [keepMetadataOnFailure].
     */
    private fun deleteUnpinned(fileName: String, keepMetadataOnFailure: Boolean): Boolean? = lock.withLock {
        if ((pins[fileName] ?: 0) > 0) return@withLock null
        val deleted = fileSystem.delete(joinPath(directory, fileName))
        if (deleted) lastAccess -= fileName
        if (deleted || !keepMetadataOnFailure) deleteMetadata(fileName)
        deleted
    }

    /** Constants of [ModelCache]. */
    public companion object {
        /**
         * Suffix of the metadata sidecar kept next to a model resolved from the Hugging Face Hub
         * ([HuggingFaceResolver.resolve] with a cache): `<fileName>.kggml.json`.
         */
        @ExperimentalKggmlApi
        public const val METADATA_SUFFIX: String = ".kggml.json"
    }
}

/**
 * Whether [fileName] names a model file directly in the cache directory: not blank, no path separator, not `.` / `..`,
 * and not a metadata sidecar or partial download (#387).
 */
private fun isValidName(fileName: String): Boolean =
    fileName.isNotBlank() && '/' !in fileName && '\\' !in fileName && fileName != "." && fileName != ".." &&
        !fileName.endsWith(ModelCache.METADATA_SUFFIX) && !fileName.endsWith(DownloadRequest.PARTIAL_SUFFIX)

private fun requireValidName(fileName: String) {
    require(isValidName(fileName)) { "invalid cache file name '$fileName'" }
}

/** Epoch milliseconds. */
internal expect fun currentTimeMillis(): Long
