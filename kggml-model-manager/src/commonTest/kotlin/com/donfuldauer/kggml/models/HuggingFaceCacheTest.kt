package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.models.HubFixtures.COMMIT
import com.donfuldauer.kggml.models.HubFixtures.FILE
import com.donfuldauer.kggml.models.HubFixtures.REPO
import com.donfuldauer.kggml.models.HubFixtures.SHA256
import com.donfuldauer.kggml.models.HubFixtures.revision
import com.donfuldauer.kggml.models.HubFixtures.revisionUrl
import com.donfuldauer.kggml.models.HubFixtures.treeUrl
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runTest

class HuggingFaceCacheTest {
    private val fs = FakeFileSystem()
    private val cache = ModelCache("/c", fs)
    private val branch = HuggingFaceFile(REPO, FILE)
    private val pinned = HuggingFaceFile(REPO, FILE, COMMIT)
    private val sidecar = "/c/$FILE${ModelCache.METADATA_SUFFIX}"

    private fun TestScope.resolver(hub: HttpTransport, endpoint: String = HubFixtures.ENDPOINT) = HuggingFaceResolver(
        transport = hub,
        endpoint = endpoint,
        maxRetries = 1,
        initialRetryDelay = 10.milliseconds,
        ioDispatcher = StandardTestDispatcher(testScheduler),
    )

    private fun pinnedHub() = FakeHubTransport().apply {
        json(revisionUrl(revision = COMMIT), revision())
        json(treeUrl(), HubFixtures.rootTree)
    }

    private fun downHub(reply: Any = FakeHubTransport.Fail) = FakeHubTransport().apply { route(revisionUrl(), reply) }

    @Test
    fun writesTheSidecarOnSuccess() = runTest {
        val r = resolver(HubFixtures.smolVlmHub()).resolve(branch, cache)
        assertFalse(r.fromCache)
        val json = HubJson.parse(fs.files.getValue(sidecar)) as Map<*, *>
        assertEquals(1L, json["format"])
        assertEquals(HubFixtures.ENDPOINT, json["endpoint"])
        assertEquals(REPO, json["repo"])
        assertEquals(FILE, json["path"])
        assertEquals("main", json["revision"])
        assertEquals(COMMIT, json["commitSha"])
        assertEquals(HubFixtures.SIZE, json["size"])
        assertEquals(SHA256, json["sha256"])
        assertEquals(HubFixtures.BLOB, json["gitBlobSha1"])
        assertTrue(json["resolvedAtMillis"] is Long)
        assertFalse(fs.files.keys.any { it.endsWith(".part") }, "written through a .part file and moved")
        resolver(HubFixtures.smolVlmHub()).resolve(branch, cache, "custom.gguf")
        assertTrue("/c/custom.gguf${ModelCache.METADATA_SUFFIX}" in fs.files)
    }

    @Test
    fun nonLfsSidecarRoundTrips() = runTest {
        val readme = HuggingFaceFile(REPO, "README.md", COMMIT)
        val online = resolver(pinnedHub()).resolve(readme, cache)
        val hub = FakeHubTransport()
        val cached = resolver(hub).resolve(readme, cache)
        assertTrue(hub.requests.isEmpty())
        assertNull(cached.sha256)
        assertEquals(online.copy(fromCache = true), cached)
    }

    @Test
    fun pinnedReferenceWithSidecarMakesNoRequest() = runTest {
        val online = resolver(pinnedHub()).resolve(pinned, cache)
        val hub = FakeHubTransport()
        val cached = resolver(hub).resolve(pinned, cache)
        assertTrue(hub.requests.isEmpty())
        assertTrue(cached.fromCache)
        assertEquals(online.copy(fromCache = true), cached)
    }

    @Test
    fun branchReferenceAsksTheHubAndFallsBackOnlyWhenUnreachable() = runTest {
        resolver(HubFixtures.smolVlmHub()).resolve(branch, cache)
        val online = HubFixtures.smolVlmHub()
        assertFalse(resolver(online).resolve(branch, cache).fromCache)
        assertEquals(2, online.requests.size, "a branch is always asked first")

        val offline = resolver(downHub()).resolve(branch, cache)
        assertTrue(offline.fromCache)
        assertEquals(COMMIT, offline.commitSha)
        assertTrue(resolver(downHub(FakeHubTransport.Reply(503))).resolve(branch, cache).fromCache)
        assertTrue(resolver(downHub(FakeHubTransport.Reply(429))).resolve(branch, cache).fromCache)
    }

    @Test
    fun unreachableHubWithoutSidecarThrows() = runTest {
        assertFailsWith<DownloadTransportException> { resolver(downHub()).resolve(branch, cache) }
        assertFalse(sidecar in fs.files)
    }

    @Test
    fun answersNeverFallBack() = runTest {
        resolver(HubFixtures.smolVlmHub()).resolve(branch, cache)
        val code = { status: Int, c: String? -> FakeHubTransport.Reply(status, if (c == null) emptyMap() else mapOf("X-Error-Code" to c)) }
        assertFailsWith<HuggingFaceNotFoundException> { resolver(downHub(code(404, "RevisionNotFound"))).resolve(branch, cache) }
        assertFailsWith<HuggingFaceAccessException> { resolver(downHub(code(403, null))).resolve(branch, cache) }
        assertFailsWith<HuggingFaceResponseException> {
            resolver(downHub(FakeHubTransport.Reply.json("not json"))).resolve(branch, cache)
        }
        assertFailsWith<DownloadHttpException> { resolver(downHub(code(400, null))).resolve(branch, cache) }
        assertTrue(sidecar in fs.files, "the sidecar is kept")
    }

    @Test
    fun corruptOrMismatchedSidecarsAreIgnoredAndRewritten() = runTest {
        val good = resolver(pinnedHub()).resolve(pinned, cache).let { fs.files.getValue(sidecar).decodeToString() }
        val variants = listOf(
            "garbage",
            "",
            "[]",
            good.replace("\"format\":1", "\"format\":2"),
            good.replace(HubFixtures.ENDPOINT, "https://mirror.example"),
            good.replace("\"repo\":\"$REPO\"", "\"repo\":\"o/other\""),
            good.replace("\"path\":\"$FILE\"", "\"path\":\"other.gguf\""),
            good.replace("\"revision\":\"$COMMIT\"", "\"revision\":\"main\""),
            good.replace("\"commitSha\":\"$COMMIT\"", "\"commitSha\":\"xyz\""),
            good.replace("\"size\":${HubFixtures.SIZE}", "\"size\":-5"),
            good.replace("\"size\":${HubFixtures.SIZE}", "\"size\":\"x\""),
            good.replace("\"sha256\":\"$SHA256\"", "\"sha256\":5"),
            good.replace("\"gitBlobSha1\":\"${HubFixtures.BLOB}\"", "\"gitBlobSha1\":null"),
        )
        for (variant in variants) {
            fs.files[sidecar] = variant.encodeToByteArray()
            val hub = pinnedHub()
            val r = resolver(hub).resolve(pinned, cache)
            assertFalse(r.fromCache, variant)
            assertEquals(2, hub.requests.size, variant)
            assertEquals(
                good.substringBefore("\"resolvedAtMillis\""),
                fs.files.getValue(sidecar).decodeToString().substringBefore("\"resolvedAtMillis\""),
            )
        }
        fs.files[sidecar] = ByteArray(70 * 1024) { ' '.code.toByte() }
        assertFalse(resolver(pinnedHub()).resolve(pinned, cache).fromCache, "oversized sidecars are ignored")
    }

    @Test
    fun pinnedSidecarNamingAnotherCommitIsIgnored() = runTest {
        val good = resolver(pinnedHub()).resolve(pinned, cache).let { fs.files.getValue(sidecar).decodeToString() }
        val otherCommit = "b".repeat(40)
        fs.files[sidecar] = good.replace("\"commitSha\":\"$COMMIT\"", "\"commitSha\":\"$otherCommit\"").encodeToByteArray()
        val hub = pinnedHub()
        val r = resolver(hub).resolve(pinned, cache)
        assertFalse(r.fromCache, "a pinned revision resolves to itself, never to the sidecar's other commit")
        assertEquals(COMMIT, r.commitSha)
        assertFalse(otherCommit in r.downloadUrl)
        assertEquals(2, hub.requests.size)
    }

    @Test
    fun sidecarOfAnotherEndpointIsNotUsed() = runTest {
        resolver(pinnedHub()).resolve(pinned, cache)
        assertFailsWith<DownloadTransportException> {
            resolver(
                FakeHubTransport().apply {
                    route("https://mirror.example/api/models/$REPO/revision/$COMMIT${HubFixtures.EXPAND}", FakeHubTransport.Fail)
                },
                "https://mirror.example",
            )
                .resolve(pinned, cache)
        }
    }

    @Test
    fun failedSidecarWriteSurfaces() = runTest {
        fs.failMoves = true
        assertFailsWith<ModelFileSystemException> { resolver(HubFixtures.smolVlmHub()).resolve(branch, cache) }
        assertNull(fs.files[sidecar], "no torn sidecar")
        assertEquals(listOf("$FILE${ModelCache.METADATA_SUFFIX}.part"), cache.clearPartialDownloads())
    }

    @Test
    fun invalidFileNamesAreRejected() = runTest {
        assertFailsWith<IllegalArgumentException> { resolver(HubFixtures.smolVlmHub()).resolve(branch, cache, "a/b") }
        assertFailsWith<IllegalArgumentException> {
            resolver(HubFixtures.smolVlmHub()).resolve(branch, cache, "x${ModelCache.METADATA_SUFFIX}")
        }
    }

    @Test
    fun cacheNeverCountsOrListsSidecars() {
        fs.files["/c/a.gguf"] = ByteArray(10)
        fs.files["/c/a.gguf${ModelCache.METADATA_SUFFIX}"] = ByteArray(100)
        fs.files["/c/orphan.gguf${ModelCache.METADATA_SUFFIX}"] = ByteArray(100)
        fs.files["/c/b.gguf${ModelCache.METADATA_SUFFIX}.part"] = ByteArray(100)
        assertEquals(listOf("a.gguf"), cache.entries().map { it.fileName })
        assertEquals(10L, cache.totalBytes())
        assertFailsWith<IllegalArgumentException> { cache.pathFor("a.gguf${ModelCache.METADATA_SUFFIX}") }
        assertEquals(
            setOf("orphan.gguf${ModelCache.METADATA_SUFFIX}", "b.gguf${ModelCache.METADATA_SUFFIX}.part"),
            cache.clearPartialDownloads().toSet(),
        )
        assertTrue("/c/a.gguf${ModelCache.METADATA_SUFFIX}" in fs.files, "a present model keeps its sidecar")
    }

    @Test
    fun removeAndTrimDeleteSidecars() {
        fs.files["/c/a.gguf"] = ByteArray(10)
        fs.files["/c/a.gguf${ModelCache.METADATA_SUFFIX}"] = ByteArray(1)
        fs.files["/c/b.gguf"] = ByteArray(10)
        fs.modified["/c/b.gguf"] = 5
        fs.files["/c/b.gguf${ModelCache.METADATA_SUFFIX}"] = ByteArray(1)
        val pin = cache.pin("a.gguf")
        assertFalse(cache.remove("a.gguf"))
        assertTrue("/c/a.gguf${ModelCache.METADATA_SUFFIX}" in fs.files, "pinned: model and sidecar kept")
        pin.close()
        assertTrue(cache.remove("a.gguf"))
        assertFalse("/c/a.gguf${ModelCache.METADATA_SUFFIX}" in fs.files)
        assertEquals(listOf("b.gguf"), cache.trimToSize(0))
        assertTrue(fs.files.isEmpty())
        fs.files["/c/c.gguf${ModelCache.METADATA_SUFFIX}"] = ByteArray(1)
        assertFalse(cache.remove("c.gguf"), "no model file")
        assertFalse("/c/c.gguf${ModelCache.METADATA_SUFFIX}" in fs.files, "a stray sidecar goes too")
    }
}
