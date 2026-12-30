package com.donfuldauer.kggml.models

import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.FlowCollector
import kotlinx.coroutines.flow.filterIsInstance
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.last
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/**
 * A model to download.
 *
 * @property url absolute `https://` URL; plain `http://` only with [allowInsecureHttp]. Redirects are followed, but
 *   never from HTTPS to plain HTTP (the download fails with [DownloadProtocolException]), and [headers] are not sent
 *   to a redirect target on another origin (scheme, host or port).
 * @property destination final file path. Bytes are written to `"$destination.part"` and atomically moved here only
 *   after the size and SHA-256 checks pass, so [destination] is never partially written.
 * @property expectedSha256 lowercase or uppercase hex SHA-256; when set, a mismatch deletes the partial file and fails
 *   with [ChecksumMismatchException], and an existing [destination] is reused only if it matches.
 * @property expectedSizeBytes when set, a different size (announced by the server or written) fails with
 *   [DownloadSizeMismatchException].
 * @property headers extra request headers (for example `Authorization`). [toString] prints the values of
 *   `Authorization`, `Proxy-Authorization` and `Cookie` as `<redacted>`.
 * @property allowInsecureHttp allow a plain `http://` [url]. Off by default: over HTTP the model bytes and [headers]
 *   (credentials) travel in clear text, so enable it only for local test servers or trusted networks, and set
 *   [expectedSha256] so the file is still verified.
 * @throws IllegalArgumentException if [url] is not an absolute `https://` URL (or `http://` with [allowInsecureHttp]),
 *   or another argument is invalid.
 */
public data class DownloadRequest(
    val url: String,
    val destination: String,
    val expectedSha256: String? = null,
    val expectedSizeBytes: Long? = null,
    val headers: Map<String, String> = emptyMap(),
    @IntroducedAt("0.4.0") val allowInsecureHttp: Boolean = false,
) {
    init {
        require(url.isNotBlank()) { "url must not be blank" }
        UrlPolicy.requestUrlError(url, allowInsecureHttp)?.let { throw IllegalArgumentException(it) }
        require(destination.isNotBlank()) { "destination must not be blank" }
        require(expectedSha256 == null || SHA256_HEX.matches(expectedSha256)) { "expectedSha256 must be 64 hex digits" }
        require(expectedSizeBytes == null || expectedSizeBytes >= 0) { "expectedSizeBytes must be >= 0" }
        require(headers.keys.none { it.equals("Range", ignoreCase = true) }) { "the Range header is managed by the downloader" }
    }

    /** Path of the partial file used while downloading. */
    val partialPath: String get() = "$destination$PARTIAL_SUFFIX"

    /** All properties, with credential header values (`Authorization`, `Proxy-Authorization`, `Cookie`) redacted. */
    override fun toString(): String {
        val shownHeaders = headers.mapValues { (name, value) ->
            if (REDACTED_HEADERS.any { it.equals(name, ignoreCase = true) }) "<redacted>" else value
        }
        return "DownloadRequest(url=$url, destination=$destination, expectedSha256=$expectedSha256, " +
            "expectedSizeBytes=$expectedSizeBytes, headers=$shownHeaders, allowInsecureHttp=$allowInsecureHttp)"
    }

    /** Constants and factory functions of [DownloadRequest]. */
    public companion object {
        /** Suffix of in-progress download files. */
        public const val PARTIAL_SUFFIX: String = ".part"
        private val SHA256_HEX = Regex("^[0-9a-fA-F]{64}$")
        private val REDACTED_HEADERS = listOf("Authorization", "Proxy-Authorization", "Cookie")
    }
}

/** Events emitted by [ModelDownloader.download]. */
public sealed interface DownloadEvent {
    /**
     * The download started; [resumedFromBytes] bytes were already present in the partial file.
     *
     * @property resumedFromBytes bytes already present in the partial file.
     * @property totalBytes the full file size, or `null` if the server did not announce it.
     */
    public data class Started(val resumedFromBytes: Long, val totalBytes: Long?) : DownloadEvent

    /**
     * [downloadedBytes] of [totalBytes] (`null` if the server did not say) are on disk.
     *
     * @property downloadedBytes bytes on disk so far.
     * @property totalBytes the full file size, or `null` if the server did not announce it.
     */
    public data class Progress(val downloadedBytes: Long, val totalBytes: Long?) : DownloadEvent {
        /** Completed fraction in `0.0..1.0`, or `null` if [totalBytes] is unknown. */
        val fraction: Double? get() = totalBytes?.takeIf { it > 0 }?.let { downloadedBytes.toDouble() / it }
    }

    /**
     * All bytes are on disk; the SHA-256 is being computed.
     *
     * @property sizeBytes size of the downloaded file in bytes.
     */
    public data class Verifying(val sizeBytes: Long) : DownloadEvent

    /**
     * The verified file is at [path].
     *
     * @property path the final destination ([DownloadRequest.destination]).
     * @property sizeBytes the file size in bytes.
     * @property sha256 the lowercase hex SHA-256 of the file.
     * @property resumedFromBytes bytes that were already in the partial file when this download started.
     * @property alreadyPresent the destination already existed (and matched [DownloadRequest.expectedSha256]), so
     *   nothing was downloaded.
     */
    public data class Completed(
        val path: String,
        val sizeBytes: Long,
        val sha256: String,
        val resumedFromBytes: Long,
        val alreadyPresent: Boolean,
    ) : DownloadEvent
}

/**
 * Resumable, chunked model downloader using HTTP Range requests.
 *
 * - Data is requested in [chunkSizeBytes] ranges and appended to `<destination>.part`. An interrupted download
 *   (network error, cancellation, app kill) resumes from the partial file's size.
 * - Network errors and HTTP 408/429/5xx are retried up to [maxRetries] times in a row with exponential backoff
 *   starting at [initialRetryDelay]; the counter resets whenever the download gets further than it was, also when the
 *   request that got it there then failed.
 * - Servers that ignore `Range` (HTTP 200) restart the download from byte 0.
 * - An HTTP 416 before the end of the file discards the partial file and restarts from byte 0. The first one restarts
 *   freely, each further one in the same download uses one of [maxRetries] (never reset by progress); one more fails
 *   with [DownloadHttpException].
 * - When the server announces no total size, a range that ends early is not taken as the end of the file (a server may
 *   send less than was requested): the next request confirms it, answered with 416 or without any content.
 * - A range response, or an HTTP 416 at the end of the partial file, announcing a different total size than an earlier
 *   response of the same download means the remote file changed: the partial file is discarded and the download
 *   restarts from byte 0, so bytes of two versions are never joined. The first such change restarts freely, each
 *   further one in the same download uses one of [maxRetries] (never reset by progress); one more fails with
 *   [DownloadSizeMismatchException]. A partial file that cannot be deleted for a restart fails with
 *   [ModelFileSystemException]. (A partial file left by an earlier download is resumed without that check; set
 *   [DownloadRequest.expectedSha256] to verify it.)
 * - An HTTP 200 without a Content-Length whose body does not have the size announced earlier in the same download was
 *   truncated, or the remote file changed: the download restarts from byte 0. A second such body of the same size is
 *   taken as the whole new file. The first restart is free, each further one in the same download uses one of
 *   [maxRetries] (never reset by progress); one more fails with [DownloadSizeMismatchException].
 * - The finished file's size and SHA-256 are verified and its bytes synced to the storage device
 *   ([FileSink.sync]) before it is atomically moved to the destination; on a
 *   mismatch the partial file is deleted so the next attempt starts clean.
 * - Downloads to the same destination in this process run one after the other (any [ModelDownloader] instance), so
 *   they never append to the same partial file; the later one then finds the finished file. "Same" means the same
 *   [DownloadRequest.destination] string: spell one file one way (for example, always through [ModelCache.pathFor]),
 *   since aliases such as `dir/./model.gguf` are not recognized. Separate processes are not coordinated.
 *
 * Collection is cancellable at chunk-read granularity; the partial file is kept for a later resume.
 */
public class ModelDownloader(
    private val transport: HttpTransport = defaultHttpTransport(),
    private val fileSystem: ModelFileSystem = defaultModelFileSystem(),
    private val chunkSizeBytes: Long = DEFAULT_CHUNK_SIZE,
    private val maxRetries: Int = 5,
    private val initialRetryDelay: Duration = 500.milliseconds,
    private val ioDispatcher: CoroutineDispatcher = modelIoDispatcher(),
    private val readBufferSize: Int = 64 * 1024,
) {
    init {
        require(chunkSizeBytes > 0) { "chunkSizeBytes must be > 0" }
        require(maxRetries >= 0) { "maxRetries must be >= 0" }
        require(readBufferSize > 0) { "readBufferSize must be > 0" }
    }

    /** Downloads [request], emitting [DownloadEvent]s and ending with [DownloadEvent.Completed]. */
    public fun download(request: DownloadRequest): Flow<DownloadEvent> =
        flow { DestinationLocks.withLock(request.destination) { run(request) } }.flowOn(ioDispatcher)

    /** Downloads [request] and returns the [DownloadEvent.Completed] event. */
    public suspend fun downloadTo(request: DownloadRequest): DownloadEvent.Completed =
        download(request).filterIsInstance<DownloadEvent.Completed>().last()

    private suspend fun FlowCollector<DownloadEvent>.run(request: DownloadRequest) {
        val expectedSha = request.expectedSha256?.lowercase()
        val dest = request.destination
        val part = request.partialPath

        if (fileSystem.exists(dest)) {
            val size = fileSystem.size(dest)
            val sizeOk = request.expectedSizeBytes == null || request.expectedSizeBytes == size
            if (sizeOk) {
                emit(DownloadEvent.Verifying(size))
                val sha = Sha256.hashFileHex(fileSystem, dest)
                if (expectedSha == null || sha == expectedSha) {
                    emit(DownloadEvent.Completed(dest, size, sha, resumedFromBytes = 0, alreadyPresent = true))
                    return
                }
            }
        }
        parentOf(dest)?.let { fileSystem.createDirectories(it) }

        var position = fileSystem.size(part).coerceAtLeast(0)
        var total: Long? = request.expectedSizeBytes
        if (total != null && position > total) {
            discardPartial(part)
            position = 0
        }
        val resumedFrom = position
        emit(DownloadEvent.Started(resumedFrom, total))

        val buffer = ByteArray(readBufferSize)
        val state = TransferState(fetchedFromStart = position == 0L)
        var failures = 0
        // The furthest position reached since the last restart: a server that starts every response over at byte 0 and
        // fails at the same point makes no progress.
        var furthest = position
        var done = total != null && position == total
        while (!done) {
            currentCoroutineContext().ensureActive()
            // Saturates: position + chunkSizeBytes can exceed Long.MAX_VALUE for a huge chunk size.
            val chunkEnd = if (position > Long.MAX_VALUE - chunkSizeBytes) Long.MAX_VALUE else position + chunkSizeBytes - 1
            val end = if (total != null) minOf(chunkEnd, total - 1) else chunkEnd
            val headers = request.headers + ("Range" to "bytes=$position-$end")
            // Before the request: a connection that fails without a response must not forget the size.
            state.total = total
            state.fullBody = false
            val outcome = try {
                transport.get(request.url, headers) { response ->
                    handleResponse(request, response, position, end, buffer, state)
                }
            } catch (e: DownloadTransportException) {
                // A truncated whole-file response announced the size (#387): keep it for the size check.
                total = state.total
                val requested = position
                position = fileSystem.size(part).coerceAtLeast(0)
                if (position < requested) state.setbacks++
                done = total != null && position >= total // failed after the last byte: nothing left to request
                if (done) continue
                // After a truncated whole-file response shrank the partial file, a range that continues it makes
                // progress before it passes the old position again; not without end, or a server that keeps doing
                // both would be asked forever.
                val reference = if (state.fullBody || state.setbacks > maxRetries.toLong() + 1) furthest else requested
                if (position > reference) failures = 0
                furthest = maxOf(furthest, position)
                failures++
                if (failures > maxRetries) throw e
                delay(initialRetryDelay * (1 shl minOf(failures - 1, 16)))
                continue
            }
            if (outcome.total != null) total = outcome.total
            if (outcome.newPosition > position || outcome.restarted) failures = 0
            if (outcome.restarted) state.fetchedFromStart = true
            position = outcome.newPosition
            furthest = if (outcome.restarted) position else maxOf(furthest, position)
            done = outcome.finished || (total != null && position >= total)
        }

        if (!fileSystem.exists(part)) fileSystem.openAppend(part).close() // empty remote file
        val size = fileSystem.size(part).coerceAtLeast(0)
        val expectedSize = request.expectedSizeBytes ?: total
        if (expectedSize != null && size != expectedSize) {
            fileSystem.delete(part)
            throw DownloadSizeMismatchException(expectedSize, size)
        }
        emit(DownloadEvent.Verifying(size))
        val sha = Sha256.hashFileHex(fileSystem, part)
        if (expectedSha != null && sha != expectedSha) {
            fileSystem.delete(part)
            throw ChecksumMismatchException(expectedSha, sha)
        }
        fileSystem.publish(part, dest)
        emit(DownloadEvent.Completed(dest, size, sha, resumedFrom, alreadyPresent = false))
    }

    private class ChunkOutcome(val newPosition: Long, val total: Long?, val finished: Boolean, val restarted: Boolean)

    /**
     * What one download knows across its requests: the file's [total] size, once announced, and whether every byte of
     * the partial file was fetched by this call from offset 0 ([fetchedFromStart]: nothing stale was resumed).
     */
    private class TransferState(var total: Long? = null, var fetchedFromStart: Boolean) {
        /** Restarts of this download because a response announced a different [total]. */
        var totalChanges = 0L

        /** Restarts of this download because of a 416 before the end of the file. */
        var unsatisfiableRestarts = 0L

        /** Restarts of this download because a whole-file response of unannounced size did not have the known [total]. */
        var unconfirmedBodies = 0L

        /** Size of the last such response, which a second one of the same size confirms. */
        var unconfirmedSize = -1L

        /** The known [total] that a whole-file response of [written] bytes contradicts, or `null` if it is the file. */
        fun totalContradictedBy(written: Long): Long? = total?.takeIf { it != written && written != unconfirmedSize }

        /** Truncated whole-file responses that left the partial file shorter than it was. */
        var setbacks = 0L

        /** Whether the current response is a whole file (HTTP 200) that replaces the partial file. */
        var fullBody = false

        /** End of the last response if it was complete but shorter than requested: possibly the end of the file. */
        var shortRangeEnd = -1L
    }

    private suspend fun FlowCollector<DownloadEvent>.handleResponse(
        request: DownloadRequest,
        response: HttpResponse,
        position: Long,
        end: Long,
        buffer: ByteArray,
        state: TransferState,
    ): ChunkOutcome {
        val knownTotal = state.total
        val status = response.statusCode
        when {
            status == 206 -> {
                val range = ContentRange.parse(response.header("Content-Range"))
                if (range == null) {
                    // Some servers answer a range past the end with an empty 206 instead of 416.
                    if (knownTotal == null && position == state.shortRangeEnd && isEmptyBody(response, buffer)) {
                        return ChunkOutcome(position, null, finished = true, restarted = false)
                    }
                    throw DownloadProtocolException("206 response without a valid Content-Range")
                }
                if (range.first != position) {
                    throw DownloadProtocolException("server returned range starting at ${range.first}, requested $position")
                }
                val total = range.total ?: knownTotal
                checkAnnouncedSize(request, total)
                if (knownTotal != null && range.total != null && range.total != knownTotal) {
                    return restartOnChangedTotal(request, state, knownTotal, range.total)
                }
                // Kept across a transport retry, like the 200 branch's: a later headerless 416 must not take a
                // truncated partial for the whole file (#387).
                if (total != null) state.total = total
                // The pattern yields first and last together, and first == position, so last is present.
                val last = range.last ?: throw DownloadProtocolException("206 Content-Range without a byte range")
                val expected = last - position + 1
                val written = copyBody(response, request.partialPath, truncate = false, position, total, buffer, expected)
                if (written == 0L) throw DownloadTransportException("empty 206 body at offset $position")
                val newPosition = position + written
                // Unknown total: a range the server ended before the requested end is the end of the file or a limit of
                // the server (RFC 9110, 15.3.7), which only the next request tells. A body shorter than its declared
                // range is a truncated response: the next request resumes after what arrived.
                state.shortRangeEnd = if (total == null && written == expected && last < end) newPosition else -1L
                return ChunkOutcome(newPosition, total, finished = false, restarted = false)
            }
            status == 200 -> {
                // Range ignored: the body is the whole file.
                val total = response.header("Content-Length")?.toLongOrNull()?.takeIf { it >= 0 }
                checkAnnouncedSize(request, total)
                // The partial file is replaced by bytes of this response from offset 0; a retry after a truncated
                // body resumes them, still knowing the announced size (#387).
                state.fetchedFromStart = true
                state.fullBody = true
                if (total != null) state.total = total
                val written = copyBody(response, request.partialPath, truncate = true, 0, total, buffer, Long.MAX_VALUE)
                if (total != null && written < total) {
                    // A truncated body (connection closed early) is a transient failure: retry, resuming after what
                    // arrived, instead of failing the size check and discarding it.
                    throw DownloadTransportException("HTTP 200 body ended after $written of $total bytes")
                }
                // An expected size is left to the final check, which reports a mismatch at once.
                val contradicted = if (total == null && request.expectedSizeBytes == null) state.totalContradictedBy(written) else null
                if (contradicted != null) return restartOnUnconfirmedBody(request, state, contradicted, written)
                return ChunkOutcome(written, total ?: written, finished = true, restarted = position > 0)
            }
            status == 416 -> return handleUnsatisfiableRange(request, response, position, state)
            status == 408 || status == 429 || status in 500..599 ->
                throw DownloadTransportException("HTTP $status for ${UrlPolicy.redact(request.url)}")
            else -> throw DownloadHttpException(status, request.url)
        }
    }

    /**
     * The remote file changed from [knownTotal] to [newTotal] bytes since an earlier response of this download: the
     * partial file holds bytes of the old version, so start over instead of appending the new one's. The first change
     * restarts freely; each further one uses a retry, so a total that keeps changing cannot restart forever.
     */
    private fun restartOnChangedTotal(request: DownloadRequest, state: TransferState, knownTotal: Long, newTotal: Long): ChunkOutcome {
        if (++state.totalChanges > maxRetries.toLong() + 1) { // Long: maxRetries may be Int.MAX_VALUE
            fileSystem.delete(request.partialPath)
            throw DownloadSizeMismatchException(knownTotal, newTotal)
        }
        discardPartial(request.partialPath)
        state.total = newTotal
        return ChunkOutcome(0, newTotal, finished = false, restarted = true)
    }

    /**
     * A whole-file response of unannounced size ended after [written] bytes, not the [knownTotal] an earlier response
     * announced: truncated, or the remote file changed. Fetch it again, bounded like the restarts on a changed total;
     * the known total stays, and a second body of [written] bytes replaces it.
     */
    private fun restartOnUnconfirmedBody(request: DownloadRequest, state: TransferState, knownTotal: Long, written: Long): ChunkOutcome {
        if (++state.unconfirmedBodies > maxRetries.toLong() + 1) {
            fileSystem.delete(request.partialPath)
            throw DownloadSizeMismatchException(knownTotal, written)
        }
        state.unconfirmedSize = written
        discardPartial(request.partialPath)
        return ChunkOutcome(0, knownTotal, finished = false, restarted = true)
    }

    /** HTTP 416 for the range at [position]: the end of the file, or a partial file to discard and fetch again. */
    private fun handleUnsatisfiableRange(
        request: DownloadRequest,
        response: HttpResponse,
        position: Long,
        state: TransferState,
    ): ChunkOutcome {
        val range = ContentRange.parse(response.header("Content-Range"))
        val knownTotal = state.total
        val total = range?.total ?: knownTotal
        val atEnd = if (total != null) {
            position == total
        } else {
            // Size unknown and not announced (no Content-Range, or an invalid "bytes */*"): when this call fetched every
            // byte so far, the requested range starts exactly at the end of the file (the file is a multiple of the
            // chunk size). Restarting would only fetch the same bytes and end here again. The same holds after a range
            // the server ended early: this 416 confirms that it was the last one.
            position > 0 && (state.fetchedFromStart || position == state.shortRangeEnd)
        }
        return when {
            // The end of a file of another size than the one the partial file was fetched from: not its last bytes.
            atEnd && total != null && knownTotal != null && total != knownTotal -> {
                checkAnnouncedSize(request, total)
                restartOnChangedTotal(request, state, knownTotal, total)
            }
            atEnd -> ChunkOutcome(position, total, finished = true, restarted = false)
            else -> {
                // The partial file is longer than the remote file (or the remote changed): start over. Bounded like the
                // restarts on a changed total: a server that refuses every range beyond an offset inside the file would
                // otherwise have the download fetch the bytes before it forever.
                if (position > 0 && ++state.unsatisfiableRestarts > maxRetries.toLong() + 1) {
                    throw DownloadHttpException(response.statusCode, request.url)
                }
                discardPartial(request.partialPath)
                if (position == 0L) throw DownloadHttpException(response.statusCode, request.url)
                ChunkOutcome(0, total, finished = false, restarted = true)
            }
        }
    }

    private suspend fun isEmptyBody(response: HttpResponse, buffer: ByteArray): Boolean {
        var n = response.read(buffer)
        while (n == 0) n = response.read(buffer)
        return n < 0
    }

    /**
     * Deletes the partial file at [path] before a restart from byte 0, which appends to it: a file that could not be
     * deleted would join the old bytes to the new ones, so that fails with [ModelFileSystemException] instead.
     */
    private fun discardPartial(path: String) {
        if (!fileSystem.delete(path) && fileSystem.exists(path)) {
            throw ModelFileSystemException("could not delete the partial file $path to restart the download")
        }
    }

    private fun checkAnnouncedSize(request: DownloadRequest, total: Long?) {
        val expected = request.expectedSizeBytes ?: return
        if (total != null && total != expected) {
            fileSystem.delete(request.partialPath)
            throw DownloadSizeMismatchException(expected, total)
        }
    }

    private suspend fun FlowCollector<DownloadEvent>.copyBody(
        response: HttpResponse,
        path: String,
        truncate: Boolean,
        startPosition: Long,
        total: Long?,
        buffer: ByteArray,
        limit: Long,
    ): Long {
        var written = 0L
        fileSystem.openAppend(path, truncate).use { sink ->
            try {
                while (written < limit) {
                    currentCoroutineContext().ensureActive()
                    val n = response.read(buffer)
                    if (n < 0) break
                    if (n == 0) continue
                    val take = minOf(n.toLong(), limit - written).toInt()
                    sink.write(buffer, 0, take)
                    written += take
                    emit(DownloadEvent.Progress(startPosition + written, total))
                }
            } finally {
                // Keep what was written so the next attempt resumes after it.
                sink.flush()
            }
        }
        return written
    }

    /** Constants and factory functions of [ModelDownloader]. */
    public companion object {
        /** Default Range chunk size (8 MiB). */
        public const val DEFAULT_CHUNK_SIZE: Long = 8L * 1024 * 1024
    }
}

/** The dispatcher blocking model-manager I/O runs on (`Dispatchers.IO`). */
public expect fun modelIoDispatcher(): CoroutineDispatcher

/**
 * One [Mutex] per download destination, shared by every [ModelDownloader] in the process, so two downloads of the
 * same file never append to the same partial file. An entry lives while a download of its destination is running or
 * waiting. The metadata sidecars of a [ModelCache], written through a partial file too, are locked the same way.
 */
internal object DestinationLocks {
    private class Holder(val mutex: Mutex, var users: Int)

    private val lock = PlatformLock()
    private val holders = HashMap<String, Holder>()

    suspend fun <T> withLock(destination: String, block: suspend () -> T): T {
        val holder = lock.withLock { holders.getOrPut(destination) { Holder(Mutex(), 0) }.also { it.users++ } }
        try {
            return holder.mutex.withLock { block() }
        } finally {
            lock.withLock { if (--holder.users == 0) holders.remove(destination) }
        }
    }

    /**
     * Runs the short, non-suspending [block] unless [destination] is being written (or waits to be); returns its
     * result, or `null` when it did not run. No writer of any destination starts while it runs.
     */
    fun <T> ifIdle(destination: String, block: () -> T): T? = lock.withLock { if (destination in holders) null else block() }
}
