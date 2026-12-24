package com.donfuldauer.kggml.models

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.time.Duration.Companion.milliseconds
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runTest

/** [ModelDownloader] when a response contradicts the file size an earlier one announced. */
class ModelDownloaderChangedSizeTest {
    private val content = ByteArray(1000) { (it * 7 + 3).toByte() }
    private val fs = FakeFileSystem()
    private val server = FakeHttpServer(content)
    private val dest = "/cache/model.gguf"
    private val part = "$dest.part"

    private fun TestScope.downloader(transport: HttpTransport = server, retries: Int = 3) = ModelDownloader(
        transport = transport,
        fileSystem = fs,
        chunkSizeBytes = 128,
        maxRetries = retries,
        initialRetryDelay = 100.milliseconds,
        ioDispatcher = StandardTestDispatcher(testScheduler),
        readBufferSize = 50,
    )

    private fun request(size: Long? = null) = DownloadRequest("https://h/m", dest, expectedSizeBytes = size)

    /** Runs [change] on the server before the request numbered [number] (from 1). */
    private fun changing(number: Int, change: () -> Unit) = object : HttpTransport {
        override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
            if (server.requests.size + 1 == number) change()
            return server.get(url, headers, handle)
        }
    }

    @Test
    fun aRemoteFileReplacedByOneEndingAtThePartialFileRestartsInsteadOfKeepingTheOldBytes() = runTest {
        // The old file's first 128 bytes are on disk when a 128-byte file replaces it: "416, bytes */128" for bytes 128-.
        val replacement = ByteArray(128) { 2 }
        val transport = changing(2) { server.content = replacement }
        val completed = downloader(transport).downloadTo(request())
        assertEquals(128L, completed.sizeBytes)
        assertContentEquals(replacement, fs.files[dest])
        assertEquals(listOf<String?>("bytes=0-127", "bytes=128-255", "bytes=0-127"), server.requests.map { it["Range"] })
    }

    @Test
    fun a416WithAnotherTotalThanExpectedFailsAtOnce() = runTest {
        val transport = changing(2) { server.content = ByteArray(128) }
        val e = assertFailsWith<DownloadSizeMismatchException> { downloader(transport).downloadTo(request(size = 1000)) }
        assertEquals(1000L, e.expectedBytes)
        assertEquals(128L, e.actualBytes)
        assertEquals(2, server.requests.size)
        assertNull(fs.files[part])
    }

    @Test
    fun aTruncatedFullBodyWithoutContentLengthIsNotTakenForTheKnownSize() = runTest {
        server.script += FakeHttpServer.Behavior.Normal
        server.script += FakeHttpServer.Behavior.IgnoreRangeUnannounced(500)
        val completed = downloader().downloadTo(request())
        assertEquals(1000L, completed.sizeBytes)
        assertContentEquals(content, fs.files[dest])
    }

    @Test
    fun aFileReplacedOnAServerThatStopsAnnouncingItsSizeCompletesOnceASecondBodyConfirmsIt() = runTest {
        for (newSize in listOf(500, 1500)) {
            server.requests.clear()
            server.content = content
            val replacement = ByteArray(newSize) { 2 }
            server.script += FakeHttpServer.Behavior.Normal
            repeat(2) { server.script += FakeHttpServer.Behavior.IgnoreRangeUnannounced(newSize) }
            val transport = changing(2) { server.content = replacement }
            val completed = downloader(transport, retries = 0).downloadTo(request())
            assertEquals(newSize.toLong(), completed.sizeBytes)
            assertContentEquals(replacement, fs.files.remove(dest))
            assertEquals(3, server.requests.size)
        }
    }

    @Test
    fun fullBodiesWithoutContentLengthThatKeepChangingSizeAreBounded() = runTest {
        server.script += FakeHttpServer.Behavior.Normal
        repeat(50) { server.script += FakeHttpServer.Behavior.IgnoreRangeUnannounced(100 + it) }
        val e = assertFailsWith<DownloadSizeMismatchException> {
            downloader(retries = 2).downloadTo(request())
        }
        assertEquals(1000L, e.expectedBytes)
        // The range, then one free restart and two that use the retries; the fourth body fails.
        assertEquals(1 + 4, server.requests.size)
        assertFalse(fs.exists(dest))
        assertNull(fs.files[part])
    }
}
