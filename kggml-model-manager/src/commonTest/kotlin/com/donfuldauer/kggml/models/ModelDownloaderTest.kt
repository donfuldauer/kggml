package com.donfuldauer.kggml.models

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.filterIsInstance
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runTest

class ModelDownloaderTest {
    private val content = ByteArray(1000) { (it * 7 + 3).toByte() }
    private val sha = Sha256.hashHex(content)
    private val fs = FakeFileSystem()
    private val server = FakeHttpServer(content)
    private val dest = "/cache/model.gguf"
    private val part = "$dest.part"

    private fun TestScope.downloader(chunk: Long = 128, retries: Int = 3) = ModelDownloader(
        transport = server,
        fileSystem = fs,
        chunkSizeBytes = chunk,
        maxRetries = retries,
        initialRetryDelay = 100.milliseconds,
        ioDispatcher = StandardTestDispatcher(testScheduler),
        readBufferSize = 50,
    )

    private fun request(sha256: String? = sha, size: Long? = content.size.toLong()) = DownloadRequest("https://h/m", dest, sha256, size)

    @Test
    fun downloadsInRangeChunksAndPromotesAtomically() = runTest {
        val events = downloader().download(request()).toList()
        assertContentEquals(content, fs.files[dest])
        assertNull(fs.files[part])
        assertEquals("/cache", fs.directories.single())
        assertEquals(DownloadEvent.Started(0, 1000), events.first())
        val completed = assertIs<DownloadEvent.Completed>(events.last())
        assertEquals(DownloadEvent.Completed(dest, 1000, sha, 0, alreadyPresent = false), completed)
        assertEquals(DownloadEvent.Verifying(1000), events[events.size - 2])
        val progress = events.filterIsInstance<DownloadEvent.Progress>()
        assertEquals(progress.map { it.downloadedBytes }.sorted(), progress.map { it.downloadedBytes })
        assertEquals(1000L, progress.last().downloadedBytes)
        assertEquals(1.0, progress.last().fraction)
        assertEquals(8, server.requests.size)
        assertEquals("bytes=0-127", server.requests.first()["Range"])
        assertEquals("bytes=896-999", server.requests.last()["Range"])
    }

    @Test
    fun theFinishedFileIsSyncedToStorageBeforeItIsMoved() = runTest {
        val _ = downloader().downloadTo(request())
        assertEquals(listOf("sync:$part", "move:$dest"), fs.events) // #539
    }

    @Test
    fun resumesFromExistingPartialFile() = runTest {
        fs.files[part] = content.copyOf(300)
        val events = downloader().download(request()).toList()
        assertEquals(DownloadEvent.Started(300, 1000), events.first())
        assertEquals("bytes=300-427", server.requests.first()["Range"])
        val completed = events.last() as DownloadEvent.Completed
        assertEquals(300L, completed.resumedFromBytes)
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun interruptedChunksAreRetriedFromTheBytesOnDisk() = runTest {
        server.script += FakeHttpServer.Behavior.Normal
        server.script += FakeHttpServer.Behavior.DropAfter(60)
        server.script += FakeHttpServer.Behavior.ConnectFail
        server.script += FakeHttpServer.Behavior.Status(503)
        val start = testScheduler.currentTime
        downloader().downloadTo(request())
        assertContentEquals(content, fs.files[dest])
        assertEquals("bytes=128-255", server.requests[1]["Range"])
        assertEquals("bytes=188-315", server.requests[2]["Range"], "resumes after the 60 bytes kept on disk")
        assertEquals("bytes=188-315", server.requests[3]["Range"])
        // Backoff 100 + 200 + 400 ms; progress after the drop does not reset it because ConnectFail/503 made none.
        assertEquals(700L, testScheduler.currentTime - start)
    }

    @Test
    fun interruptedDownloadResumesInANewCollection() = runTest {
        server.script += FakeHttpServer.Behavior.Normal
        server.script += FakeHttpServer.Behavior.DropAfter(10)
        repeat(3) { server.script += FakeHttpServer.Behavior.ConnectFail }
        val d = downloader(retries = 2)
        assertFailsWith<DownloadTransportException> { d.downloadTo(request()) }
        assertEquals(138, fs.files[part]!!.size, "partial bytes are kept for resume")
        assertNull(fs.files[dest])
        val completed = d.downloadTo(request())
        assertEquals(138L, completed.resumedFromBytes)
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun checksumMismatchDeletesPartialAndFails() = runTest {
        val wrong = "0".repeat(64)
        val e = assertFailsWith<ChecksumMismatchException> { downloader().downloadTo(request(sha256 = wrong)) }
        assertEquals(wrong, e.expectedSha256)
        assertEquals(sha, e.actualSha256)
        assertNull(fs.files[part])
        assertNull(fs.files[dest])
    }

    @Test
    fun corruptResumedPrefixIsCaughtBySha() = runTest {
        fs.files[part] = ByteArray(300) // zeros, not the real prefix
        assertFailsWith<ChecksumMismatchException> { downloader().downloadTo(request()) }
        assertNull(fs.files[part])
        // Next attempt starts clean and succeeds.
        downloader().downloadTo(request())
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun uppercaseExpectedShaIsAccepted() = runTest {
        downloader().downloadTo(request(sha256 = sha.uppercase()))
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun sizeMismatchesFail() = runTest {
        val e = assertFailsWith<DownloadSizeMismatchException> { downloader().downloadTo(request(size = 999)) }
        assertEquals(999L, e.expectedBytes)
        assertEquals(1000L, e.actualBytes)
        assertNull(fs.files[part])
        // The partial file is longer than the expected size → discarded and restarted.
        fs.files[part] = ByteArray(2000)
        downloader().downloadTo(request())
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun serverIgnoringRangeRestartsFromZero() = runTest {
        fs.files[part] = content.copyOf(400)
        server.script += FakeHttpServer.Behavior.IgnoreRange
        val completed = downloader().downloadTo(request())
        assertEquals(1, server.requests.size)
        assertContentEquals(content, fs.files[dest])
        assertEquals(400L, completed.resumedFromBytes)
    }

    @Test
    fun unknownSizeDownloadsUntilShortChunk() = runTest {
        repeat(20) { server.script += FakeHttpServer.Behavior.UnknownTotal }
        val events = downloader().download(request(sha256 = null, size = null)).toList()
        assertEquals(DownloadEvent.Started(0, null), events.first())
        assertNull(events.filterIsInstance<DownloadEvent.Progress>().first().fraction)
        assertContentEquals(content, fs.files[dest])
        assertEquals(sha, (events.last() as DownloadEvent.Completed).sha256)
    }

    @Test
    fun exactMultipleOfChunkWithUnknownSizeEndsOn416() = runTest {
        server.content = content.copyOf(512)
        repeat(4) { server.script += FakeHttpServer.Behavior.UnknownTotal }
        downloader().downloadTo(request(sha256 = null, size = null))
        assertEquals(512, fs.files[dest]!!.size)
        assertEquals("bytes=512-639", server.requests.last()["Range"])
    }

    @Test
    fun partialLongerThanRemoteRestarts() = runTest {
        server.content = content.copyOf(100)
        fs.files[part] = ByteArray(300)
        downloader().downloadTo(request(sha256 = null, size = null))
        assertContentEquals(content.copyOf(100), fs.files[dest])
    }

    @Test
    fun permanentHttpErrorsAndProtocolViolationsFailFast() = runTest {
        server.script += FakeHttpServer.Behavior.Status(404)
        val e = assertFailsWith<DownloadHttpException> { downloader().downloadTo(request()) }
        assertEquals(404, e.statusCode)
        assertEquals(1, server.requests.size)

        server.script += FakeHttpServer.Behavior.WrongOffset
        assertFailsWith<DownloadProtocolException> { downloader().downloadTo(request()) }
        server.script += FakeHttpServer.Behavior.NoContentRange
        assertFailsWith<DownloadProtocolException> { downloader().downloadTo(request()) }
    }

    @Test
    fun emptyRemoteFileDownloadsAsEmptyFile() = runTest {
        server.content = ByteArray(0)
        val completed = downloader().downloadTo(request(sha256 = null, size = null))
        assertEquals(0L, completed.sizeBytes)
        assertEquals(Sha256.hashHex(ByteArray(0)), completed.sha256)
        assertContentEquals(ByteArray(0), fs.files[dest])
    }

    @Test
    fun announcedSizeDifferentFromExpectedFails() = runTest {
        server.content = content.copyOf(900)
        assertFailsWith<DownloadSizeMismatchException> { downloader().downloadTo(request(sha256 = null)) }
        server.script += FakeHttpServer.Behavior.IgnoreRange
        assertFailsWith<DownloadSizeMismatchException> { downloader().downloadTo(request(sha256 = null)) }
    }

    @Test
    fun retriesAreBounded() = runTest {
        repeat(10) { server.script += FakeHttpServer.Behavior.Status(500) }
        assertFailsWith<DownloadTransportException> { downloader(retries = 2).downloadTo(request()) }
        assertEquals(3, server.requests.size)
    }

    @Test
    fun existingVerifiedDestinationIsReused() = runTest {
        fs.files[dest] = content.copyOf()
        val events = downloader().download(request()).toList()
        assertEquals(DownloadEvent.Completed(dest, 1000, sha, 0, alreadyPresent = true), events.last())
        assertTrue(server.requests.isEmpty())
        // Without an expected SHA any existing file is accepted.
        assertTrue(downloader().downloadTo(request(sha256 = null)).alreadyPresent)
        // A stale destination with the wrong content is downloaded again.
        fs.files[dest] = ByteArray(1000)
        assertFalse(downloader().downloadTo(request()).alreadyPresent)
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun cancellationKeepsPartialFile() = runTest {
        val d = downloader()
        val progress = d.download(request()).filterIsInstance<DownloadEvent.Progress>().first { it.downloadedBytes >= 300 }
        assertTrue(progress.downloadedBytes >= 300)
        val kept = fs.files[part]!!.size
        assertTrue(kept >= 300)
        assertNull(fs.files[dest])
        val completed = d.downloadTo(request())
        assertEquals(kept.toLong(), completed.resumedFromBytes)
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun requestValidation() {
        assertFailsWith<IllegalArgumentException> { DownloadRequest("", dest) }
        assertFailsWith<IllegalArgumentException> { DownloadRequest("https://h/m", " ") }
        assertFailsWith<IllegalArgumentException> { DownloadRequest("https://h/m", dest, expectedSha256 = "abc") }
        assertFailsWith<IllegalArgumentException> { DownloadRequest("https://h/m", dest, expectedSizeBytes = -1) }
        assertFailsWith<IllegalArgumentException> { DownloadRequest("https://h/m", dest, headers = mapOf("range" to "x")) }
        assertFailsWith<IllegalArgumentException> { ModelDownloader(FakeHttpServer(ByteArray(0)), FakeFileSystem(), chunkSizeBytes = 0) }
        assertFailsWith<IllegalArgumentException> { ModelDownloader(FakeHttpServer(ByteArray(0)), FakeFileSystem(), maxRetries = -1) }
        assertEquals("$dest.part", DownloadRequest("https://h/m", dest).partialPath)
    }

    @Test
    fun extraHeadersAreSent() = runTest {
        downloader().downloadTo(DownloadRequest("https://h/m", dest, headers = mapOf("Authorization" to "Bearer t")))
        assertTrue(server.requests.all { it["Authorization"] == "Bearer t" })
    }

    @Test
    fun contentRangeParsing() {
        assertEquals(ContentRange(0, 9, 100), ContentRange.parse("bytes 0-9/100"))
        assertEquals(ContentRange(5, 9, null), ContentRange.parse("BYTES 5-9/*"))
        assertEquals(ContentRange(null, null, 100), ContentRange.parse("bytes */100"))
        assertNull(ContentRange.parse("bytes 9-5/100"))
        assertNull(ContentRange.parse("items 0-1/2"))
        assertNull(ContentRange.parse(null))
    }

    @Test
    fun writtenSizeDifferentFromExpectedFailsAfterTheLastChunk() = runTest {
        // 206 responses never announce a total, so the 200-byte shortfall only shows once the server runs out.
        repeat(20) { server.script += FakeHttpServer.Behavior.UnknownTotal }
        val e = assertFailsWith<DownloadSizeMismatchException> { downloader().downloadTo(request(sha256 = null, size = 1200)) }
        assertEquals(1200L, e.expectedBytes)
        assertEquals(1000L, e.actualBytes)
        assertNull(fs.files[part], "the partial file is deleted")
        assertNull(fs.files[dest])
    }

    @Test
    fun progressFractionStaysInRange() {
        assertEquals(0.25, DownloadEvent.Progress(50, 200).fraction)
        assertNull(DownloadEvent.Progress(50, null).fraction)
        assertNull(DownloadEvent.Progress(0, 0).fraction, "an empty total has no fraction rather than NaN")
    }

    @Test
    fun contentRangeEdgeCases() {
        assertEquals(ContentRange(7, 7, 8), ContentRange.parse("bytes 7-7/8"), "a single byte")
        assertEquals(ContentRange(0, 0, 1), ContentRange.parse("  bytes 0-0/1  "))
        assertNull(ContentRange.parse("bytes 0-/10"))
        assertNull(ContentRange.parse("bytes -1-5/10"))
        assertNull(ContentRange.parse(""))
    }

    /** A transport answering every request with [status], [responseHeaders] (lowercase names) and [body]. */
    private class FixedResponseTransport(
        val status: Int,
        val body: ByteArray,
        val responseHeaders: Map<String, String> = emptyMap(),
    ) : HttpTransport {
        var requests = 0

        override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
            requests++
            var pos = 0
            return handle(
                object : HttpResponse {
                    override val statusCode = status
                    override fun header(name: String) = responseHeaders[name.lowercase()]
                    override suspend fun read(buffer: ByteArray): Int {
                        if (pos >= body.size) return -1
                        val n = minOf(buffer.size, body.size - pos)
                        body.copyInto(buffer, 0, pos, pos + n)
                        pos += n
                        return n
                    }
                },
            )
        }
    }

    private fun TestScope.downloaderWith(transport: HttpTransport, retries: Int = 3) = ModelDownloader(
        transport = transport,
        fileSystem = fs,
        chunkSizeBytes = 128,
        maxRetries = retries,
        initialRetryDelay = 100.milliseconds,
        ioDispatcher = StandardTestDispatcher(testScheduler),
        readBufferSize = 50,
    )

    @Test
    fun emptyPartialContentIsRetriedThenFails() = runTest {
        val transport = FixedResponseTransport(206, ByteArray(0), mapOf("content-range" to "bytes 0-127/1000"))
        val e = assertFailsWith<DownloadTransportException> { downloaderWith(transport, retries = 2).downloadTo(request()) }
        assertEquals("empty 206 body at offset 0", e.message)
        assertEquals(3, transport.requests, "the first attempt plus 2 retries")
    }

    @Test
    fun fullResponseWithoutContentLengthUsesTheBytesWritten() = runTest {
        val transport = FixedResponseTransport(200, content)
        val events = downloaderWith(transport).download(request(size = null)).toList()
        assertEquals(DownloadEvent.Started(0, null), events.first())
        assertNull(events.filterIsInstance<DownloadEvent.Progress>().first().totalBytes)
        assertEquals(DownloadEvent.Completed(dest, 1000, sha, 0, alreadyPresent = false), events.last())
        assertEquals(1, transport.requests)
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun requestTimeoutAndTooManyRequestsAreRetried() = runTest {
        server.script += FakeHttpServer.Behavior.Status(408)
        server.script += FakeHttpServer.Behavior.Status(429)
        server.script += FakeHttpServer.Behavior.Status(599)
        downloader().downloadTo(request())
        assertContentEquals(content, fs.files[dest])
        assertEquals(List(4) { "bytes=0-127" }, server.requests.take(4).map { it["Range"] })
        // 4xx other than 408/429/416 are permanent; 600 is not a 5xx.
        for (status in listOf(400, 401, 410, 600)) {
            server.script += FakeHttpServer.Behavior.Status(status)
            fs.files.remove(dest)
            assertEquals(status, assertFailsWith<DownloadHttpException> { downloader().downloadTo(request()) }.statusCode)
        }
    }

    @Test
    fun unsatisfiableRangeAtOffsetZeroFails() = runTest {
        // 416 for "bytes=0-127" of a file expected to hold 1000 bytes: nothing to resume from, so it is an error.
        server.script += FakeHttpServer.Behavior.Status(416)
        val e = assertFailsWith<DownloadHttpException> { downloader().downloadTo(request()) }
        assertEquals(416, e.statusCode)
        assertEquals("https://h/m", e.url)
        assertEquals(1, server.requests.size)
    }

    @Test
    fun existingDestinationOfTheWrongSizeIsDownloadedAgain() = runTest {
        fs.files[dest] = ByteArray(10)
        val events = downloader().download(request()).toList()
        assertEquals(DownloadEvent.Started(0, 1000), events.first(), "the stale file is not even hashed")
        assertFalse((events.last() as DownloadEvent.Completed).alreadyPresent)
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun destinationWithoutADirectoryCreatesNoDirectories() = runTest {
        downloader().downloadTo(DownloadRequest("https://h/m", "model.gguf", sha))
        assertTrue(fs.directories.isEmpty())
        assertContentEquals(content, fs.files["model.gguf"])
        assertFailsWith<IllegalArgumentException> { ModelDownloader(server, fs, readBufferSize = 0) }
    }

    @Test
    fun toStringRedactsCredentialHeaders() {
        val request = DownloadRequest(
            "https://h/m",
            dest,
            headers = mapOf(
                "authorization" to "Bearer hf_secret",
                "Proxy-Authorization" to "Basic abc",
                "COOKIE" to "s=1",
                "X-Trace" to "42",
            ),
        )
        val text = request.toString()
        listOf("hf_secret", "Basic abc", "s=1").forEach { assertFalse(it in text, text) }
        assertEquals(
            "DownloadRequest(url=https://h/m, destination=$dest, expectedSha256=null, expectedSizeBytes=null, " +
                "headers={authorization=<redacted>, Proxy-Authorization=<redacted>, COOKIE=<redacted>, X-Trace=42}, " +
                "allowInsecureHttp=false)",
            text,
        )
    }

    @Test
    fun chunkAlignedUnknownSizeEndsOn416WithoutContentRange() = runTest {
        // #387 B016: a 416 with neither a Content-Range nor a known total used to restart from 0, forever.
        server.content = content.copyOf(512)
        repeat(4) { server.script += FakeHttpServer.Behavior.UnknownTotal }
        server.script += FakeHttpServer.Behavior.Status(416)
        downloader().downloadTo(request(sha256 = null, size = null))
        assertContentEquals(content.copyOf(512), fs.files[dest])
        assertEquals(5, server.requests.size)
    }

    @Test
    fun resumedUnknownSizeRestartsOnceOn416WithoutContentRange() = runTest {
        // A resumed partial file may be stale: the first such 416 restarts from 0, the next one ends the download.
        server.content = content.copyOf(256)
        fs.files[part] = content.copyOf(256)
        server.script += FakeHttpServer.Behavior.Status(416)
        repeat(2) { server.script += FakeHttpServer.Behavior.UnknownTotal }
        server.script += FakeHttpServer.Behavior.Status(416)
        downloader().downloadTo(request(sha256 = null, size = null))
        assertEquals(listOf("bytes=256-383", "bytes=0-127", "bytes=128-255", "bytes=256-383"), server.requests.map { it["Range"] })
        assertContentEquals(content.copyOf(256), fs.files[dest])
    }

    @Test
    fun shortBodyOfAnUnknownSizeRangeIsResumedNotTakenAsTheEnd() = runTest {
        // #387 B017: "bytes 0-127/*" delivering 50 bytes is a truncated response; the file continues.
        server.script += FakeHttpServer.Behavior.ShortBody(50)
        repeat(20) { server.script += FakeHttpServer.Behavior.UnknownTotal }
        downloader().downloadTo(request(sha256 = null, size = null))
        assertContentEquals(content, fs.files[dest])
        assertEquals("bytes=50-177", server.requests[1]["Range"])
    }

    @Test
    fun truncatedFullBodyIsRetriedAndResumed() = runTest {
        // #387 B020: a 200 body shorter than its Content-Length is retried, keeping what arrived.
        server.script += FakeHttpServer.Behavior.IgnoreRangeShortBody(400)
        val completed = downloader().downloadTo(request())
        assertContentEquals(content, fs.files[dest])
        assertEquals("bytes=400-527", server.requests[1]["Range"])
        assertEquals(sha, completed.sha256)
    }

    @Test
    fun aTruncatedFullBodyKeepsTheAnnouncedSizeForTheRetry() = runTest {
        // #387: with no expected size or checksum, a headerless 416 after a truncated 200 must not complete the
        // 400 bytes that arrived: the 200 announced 1000.
        server.script += FakeHttpServer.Behavior.IgnoreRangeShortBody(400)
        server.script += FakeHttpServer.Behavior.Status(416)
        val completed = downloader().downloadTo(request(sha256 = null, size = null))
        assertEquals(content.size.toLong(), completed.sizeBytes)
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun anInterruptedRangeKeepsTheAnnouncedSizeForTheRetry() = runTest {
        // #387: the same for a 206 whose body was cut off: its Content-Range announced the total.
        server.script += FakeHttpServer.Behavior.DropAfter(50)
        server.script += FakeHttpServer.Behavior.Status(416)
        val completed = downloader().downloadTo(request(sha256 = null, size = null))
        assertEquals(content.size.toLong(), completed.sizeBytes)
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun concurrentDownloadsOfOneDestinationDoNotShareThePartialFile() = runTest {
        // #387 B019: both used to append to the same .part file.
        val first = async { downloader().downloadTo(request()) }
        val second = async { downloader().downloadTo(request()) }
        assertFalse(first.await().alreadyPresent)
        assertTrue(second.await().alreadyPresent)
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun aRemoteFileReplacedMidDownloadRestartsInsteadOfMixingVersions() = runTest {
        // The first chunk comes from a 1000-byte file, then the server serves a 600-byte replacement: its Content-Range
        // announces another total, so the partial file (bytes of the old version) is discarded and fetched again.
        val replacement = ByteArray(600) { (it * 13 + 1).toByte() }
        val swapping = object : HttpTransport {
            override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
                if (server.requests.isNotEmpty()) server.content = replacement
                return server.get(url, headers, handle)
            }
        }
        val completed = downloaderWith(swapping, retries = 0).downloadTo(request(sha256 = null, size = null))
        assertEquals(replacement.size.toLong(), completed.sizeBytes)
        assertContentEquals(replacement, fs.files[dest])
        assertEquals(0L, completed.resumedFromBytes)
    }

    @Test
    fun aRestartWhosePartialFileCannotBeDeletedFailsInsteadOfAppendingToIt() = runTest {
        // As above, but the stale partial file stays: restarting at 0 would append the new version's bytes to it.
        val replacement = ByteArray(600) { (it * 13 + 1).toByte() }
        val swapping = object : HttpTransport {
            override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
                if (server.requests.isNotEmpty()) server.content = replacement
                return server.get(url, headers, handle)
            }
        }
        fs.undeletable += part
        assertFailsWith<ModelFileSystemException> {
            downloaderWith(swapping, retries = 0).downloadTo(request(sha256 = null, size = null))
        }
        assertContentEquals(content.copyOf(128), fs.files[part], "nothing was appended to the stale bytes")
        assertEquals(2, server.requests.size)
        assertFalse(fs.exists(dest))
    }

    @Test
    fun aRemoteTotalThatKeepsChangingFailsAfterMaxRetriesRestarts() = runTest {
        // Every response announces another total: without a bound the download would restart forever.
        val versions = listOf(content, ByteArray(600) { (it * 13 + 1).toByte() })
        val alternating = object : HttpTransport {
            override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
                check(server.requests.size < 50) { "the download kept restarting" }
                server.content = versions[server.requests.size % 2]
                return server.get(url, headers, handle)
            }
        }
        val e = assertFailsWith<DownloadSizeMismatchException> {
            downloaderWith(alternating, retries = 2).downloadTo(request(sha256 = null, size = null))
        }
        assertEquals(600L, e.expectedBytes, "the total announced before")
        assertEquals(1000L, e.actualBytes, "the total announced now")
        // The first change restarts freely, the next two use the retries, the fourth fails.
        assertEquals(5, server.requests.size)
        assertFalse(fs.exists(part))
        assertFalse(fs.exists(dest))
    }

    @Test
    fun theFreeRestartOnAChangedTotalSurvivesTheLargestRetryBudget() = runTest {
        // maxRetries + 1 must not wrap to Int.MIN_VALUE and turn the free first restart into a failure.
        val replacement = ByteArray(600) { (it * 13 + 1).toByte() }
        val swapping = object : HttpTransport {
            override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
                if (server.requests.isNotEmpty()) server.content = replacement
                return server.get(url, headers, handle)
            }
        }
        val completed = downloaderWith(swapping, retries = Int.MAX_VALUE).downloadTo(request(sha256 = null, size = null))
        assertContentEquals(replacement, fs.files[dest])
        assertEquals(0L, completed.resumedFromBytes)
    }

    @Test
    fun rangeEndSaturatesInsteadOfOverflowingForAHugeChunkSize() = runTest {
        fs.files[part] = content.copyOf(10)
        val completed = downloader(chunk = Long.MAX_VALUE).downloadTo(request(sha256 = null, size = null))
        assertEquals("bytes=10-${Long.MAX_VALUE}", server.requests.first()["Range"])
        assertContentEquals(content, fs.files[dest])
        assertEquals(10L, completed.resumedFromBytes)
    }

    @Test
    fun interruptionsThatMakeProgressDoNotUseUpTheRetries() = runTest {
        repeat(8) { server.script += FakeHttpServer.Behavior.DropAfter(100) }
        val _ = downloader(retries = 2).downloadTo(request())
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun interruptionsOfRestartedFullBodiesThatGetNoFurtherAreBounded() = runTest {
        // Every response starts over at byte 0 and ends before more than the first one delivered: no progress.
        listOf(300, 200, 300, 100, 300, 300).forEach { server.script += FakeHttpServer.Behavior.IgnoreRangeShortBody(it) }
        assertFailsWith<DownloadTransportException> { downloader(retries = 2).downloadTo(request()) }
        assertEquals(3, server.requests.size)
    }

    @Test
    fun aConnectFailureOnTheFirstRequestKeepsTheExpectedSize() = runTest {
        server.script += FakeHttpServer.Behavior.ConnectFail
        repeat(20) { server.script += FakeHttpServer.Behavior.UnknownTotal }
        val events = downloader().download(request()).toList()
        assertEquals(listOf<Long?>(1000L), events.filterIsInstance<DownloadEvent.Progress>().map { it.totalBytes }.distinct())
        assertEquals("bytes=896-999", server.requests.last()["Range"])
    }

    @Test
    fun aConnectionLostAfterTheLastByteEndsTheDownload() = runTest {
        server.script += FakeHttpServer.Behavior.IgnoreRangeDropAtEnd
        val _ = downloader(retries = 0).downloadTo(request())
        assertContentEquals(content, fs.files[dest])
        assertEquals(listOf<String?>("bytes=0-127"), server.requests.map { it["Range"] })
    }

    @Test
    fun chunkAlignedUnknownSizeEndsOn416WithAnUnknownTotal() = runTest {
        server.content = content.copyOf(256)
        repeat(2) { server.script += FakeHttpServer.Behavior.UnknownTotal }
        server.script += FakeHttpServer.Behavior.Status(416, contentRange = "bytes */*")
        val completed = downloader().downloadTo(request(sha256 = null, size = null))
        assertEquals(256L, completed.sizeBytes)
        assertEquals(3, server.requests.size)
    }

    @Test
    fun errorMessagesDoNotContainUrlCredentials() = runTest {
        val request = DownloadRequest("https://user:pw@h/m.bin?X-Amz-Signature=SECRET", dest)
        server.script += FakeHttpServer.Behavior.Status(403)
        val denied = assertFailsWith<DownloadHttpException> { downloader().downloadTo(request) }
        assertEquals("HTTP 403 for https://h/m.bin", denied.message)
        assertEquals(request.url, denied.url)
        server.script += FakeHttpServer.Behavior.Status(503)
        val unavailable = assertFailsWith<DownloadTransportException> { downloader(retries = 0).downloadTo(request) }
        assertEquals("HTTP 503 for https://h/m.bin", unavailable.message)
    }

    @Test
    fun clearingPartialDownloadsKeepsTheFilesOfARunningDownload() = runTest {
        val cache = ModelCache("/cache", fs)
        val sidecar = "$dest${ModelCache.METADATA_SUFFIX}"
        fs.files["/cache/abandoned.gguf.part"] = ByteArray(3)
        fs.files[sidecar] = ByteArray(1)
        val cleared = ArrayList<List<String>>()
        downloader().download(request(sha256 = null, size = null)).collect { event ->
            if (event is DownloadEvent.Progress && event.downloadedBytes in 300..310) cleared += cache.clearPartialDownloads()
        }
        assertEquals(listOf("abandoned.gguf.part"), cleared.flatten())
        assertContentEquals(content, fs.files[dest])
        assertTrue(fs.exists(sidecar))
        // Nothing runs any more: a leftover partial file of the same model is abandoned.
        fs.files[part] = ByteArray(3)
        assertEquals(listOf("model.gguf.part"), cache.clearPartialDownloads())
    }

    /** Answers 416 with [contentRange] to every range starting at or beyond [limit]; fails the test if it never ends. */
    private fun rangeLimit(limit: Long, contentRange: String?) = object : HttpTransport {
        override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
            check(server.requests.size < 100) { "the download kept restarting" }
            val first = headers.getValue("Range").removePrefix("bytes=").substringBefore('-').toLong()
            if (first >= limit) server.script += FakeHttpServer.Behavior.Status(416, contentRange)
            return server.get(url, headers, handle)
        }
    }

    @Test
    fun a416BelowTheAnnouncedSizeFailsAfterMaxRetriesRestarts() = runTest {
        for (contentRange in listOf("bytes */1000", null)) {
            server.requests.clear()
            val e = assertFailsWith<DownloadHttpException> {
                downloaderWith(rangeLimit(256, contentRange), retries = 2).downloadTo(request(sha256 = null, size = null))
            }
            assertEquals(416, e.statusCode)
            // The first 416 restarts freely, the next two use the retries, the fourth fails.
            assertEquals(4 * 3, server.requests.size)
            assertFalse(fs.exists(dest))
            fs.files.remove(part)
        }
    }

    @Test
    fun progressAfterATruncatedFullBodyDoesNotUseUpTheRetries() = runTest {
        fs.files[part] = content.copyOf(500)
        server.script += FakeHttpServer.Behavior.IgnoreRangeShortBody(100)
        repeat(6) { server.script += FakeHttpServer.Behavior.DropAfter(50) }
        val _ = downloader(retries = 3).downloadTo(request())
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun truncatedFullBodiesThatKeepUndoingTheProgressAreBounded() = runTest {
        // Every interrupted range gets 50 bytes further, then a truncated 200 throws them away again.
        repeat(50) {
            server.script += FakeHttpServer.Behavior.IgnoreRangeShortBody(100)
            server.script += FakeHttpServer.Behavior.DropAfter(50)
        }
        assertFailsWith<DownloadTransportException> { downloader(retries = 2).downloadTo(request()) }
        assertTrue(server.requests.size < 20, "${server.requests.size} requests")
    }

    /** Serves at most [cap] bytes per range with an unknown total, and [pastEnd] beyond the end of the file. */
    private fun cappedRanges(cap: Int, pastEnd: FakeHttpServer.Behavior) = object : HttpTransport {
        override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
            val (first, last) = headers.getValue("Range").removePrefix("bytes=").split('-').map { it.toLong() }
            server.script += if (first >= server.content.size) pastEnd else FakeHttpServer.Behavior.UnknownTotal
            return server.get(url, headers + ("Range" to "bytes=$first-${minOf(last, first + cap - 1)}"), handle)
        }
    }

    @Test
    fun rangesCappedByTheServerWithAnUnknownTotalAreFollowedToTheEnd() = runTest {
        for (contentRange in listOf("bytes */1000", "bytes */*", null)) {
            val pastEnd = FakeHttpServer.Behavior.Status(416, contentRange)
            val completed = downloaderWith(cappedRanges(100, pastEnd)).downloadTo(request(sha256 = null, size = null))
            assertEquals(1000L, completed.sizeBytes)
            assertContentEquals(content, fs.files.remove(dest))
        }
    }

    @Test
    fun anEmptyRangeAfterAShortOneConfirmsTheEnd() = runTest {
        // Past the end some servers answer 206 without a byte range and without a body instead of 416.
        for (contentRange in listOf("bytes 1000-999/*", null)) {
            val pastEnd = FakeHttpServer.Behavior.Status(206, contentRange)
            val completed = downloaderWith(cappedRanges(100, pastEnd)).downloadTo(request(sha256 = null, size = null))
            assertEquals(1000L, completed.sizeBytes)
            assertContentEquals(content, fs.files.remove(dest))
        }
    }

    @Test
    fun aResumedUnknownSizeDownloadIsNotRestartedByThe416ThatConfirmsItsEnd() = runTest {
        fs.files[part] = content.copyOf(896)
        server.script += FakeHttpServer.Behavior.UnknownTotal
        server.script += FakeHttpServer.Behavior.Status(416)
        val completed = downloader().downloadTo(request(sha256 = null, size = null))
        assertEquals(listOf<String?>("bytes=896-1023", "bytes=1000-1127"), server.requests.map { it["Range"] })
        assertEquals(896L, completed.resumedFromBytes)
        assertContentEquals(content, fs.files[dest])
    }
}
