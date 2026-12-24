package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.models.HubFixtures.COMMIT
import com.donfuldauer.kggml.models.HubFixtures.DOWNLOAD_URL
import com.donfuldauer.kggml.models.HubFixtures.FILE
import com.donfuldauer.kggml.models.HubFixtures.REPO
import com.donfuldauer.kggml.models.HubFixtures.SHA256
import com.donfuldauer.kggml.models.HubFixtures.SIZE
import com.donfuldauer.kggml.models.HubFixtures.revision
import com.donfuldauer.kggml.models.HubFixtures.revisionUrl
import com.donfuldauer.kggml.models.HubFixtures.treeUrl
import com.donfuldauer.kggml.models.HuggingFaceNotFoundException.Kind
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

class HuggingFaceResolverTest {
    private val smol = HuggingFaceFile(REPO, FILE)

    private fun TestScope.resolver(
        hub: HttpTransport,
        token: String? = null,
        retries: Int = 3,
        endpoint: String = HubFixtures.ENDPOINT,
    ) = HuggingFaceResolver(
        transport = hub,
        endpoint = endpoint,
        token = token,
        maxRetries = retries,
        initialRetryDelay = 100.milliseconds,
        ioDispatcher = StandardTestDispatcher(testScheduler),
    )

    @Test
    fun resolvesTheSmolVlmModel() = runTest {
        val hub = HubFixtures.smolVlmHub()
        val r = resolver(hub).resolve(smol)
        assertEquals(ResolvedHuggingFaceFile(smol, COMMIT, SIZE, SHA256, HubFixtures.BLOB, DOWNLOAD_URL), r)
        assertEquals(
            "https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/" +
                "b9e4379657e1450d04d02eec8e345667265b0a00/SmolVLM-256M-Instruct-Q8_0.gguf",
            r.downloadUrl,
        )
        assertEquals(listOf(revisionUrl(), treeUrl()), hub.requests.map { it.url })
        assertTrue(hub.requests.all { it.headers == mapOf("Accept" to "application/json") }, "no token, no Authorization")
        assertTrue(hub.requests.first().url.contains("?expand%5B%5D=sha&expand%5B%5D=gated"))
    }

    @Test
    fun resolvesInSubdirectoriesWithEncoding() = runTest {
        val file = HuggingFaceFile(REPO, "original dir/ü/model q.gguf", "refs/pr/1")
        val hub = FakeHubTransport()
        hub.json(revisionUrl(revision = "refs%2Fpr%2F1"), revision())
        hub.json(
            treeUrl(dir = "original%20dir/%C3%BC"),
            "[" + HubFixtures.lfsEntry(path = "original dir/ü/other.gguf") + "," + HubFixtures.lfsEntry(path = file.path) + "]",
        )
        val r = resolver(hub).resolve(file)
        assertEquals("${HubFixtures.ENDPOINT}/$REPO/resolve/$COMMIT/original%20dir/%C3%BC/model%20q.gguf", r.downloadUrl)
        assertEquals(SHA256, r.sha256)
    }

    @Test
    fun nonLfsFilesHaveNoSha256() = runTest {
        val r = resolver(HubFixtures.smolVlmHub()).resolve(HuggingFaceFile(REPO, "README.md"))
        assertNull(r.sha256)
        assertEquals(268L, r.sizeBytes)
        val request = resolver(HubFixtures.smolVlmHub()).downloadRequest(r, "/m/README.md")
        assertNull(request.expectedSha256)
        assertEquals(268L, request.expectedSizeBytes)
    }

    @Test
    fun uppercaseDigestsAreLowercased() = runTest {
        val hub = FakeHubTransport()
        hub.json(revisionUrl(), revision())
        hub.json(treeUrl(), "[" + HubFixtures.lfsEntry(sha256 = SHA256.uppercase(), oid = HubFixtures.BLOB.uppercase()) + "]")
        val r = resolver(hub).resolve(smol)
        assertEquals(SHA256, r.sha256)
        assertEquals(HubFixtures.BLOB, r.gitBlobSha1)
    }

    @Test
    fun followsTreePagesAndStopsWhenFound() = runTest {
        val hub = FakeHubTransport()
        hub.json(revisionUrl(), revision())
        val page2 = "${treeUrl()}?expand=false&recursive=false&limit=5&cursor=abc"
        val page3 = "${treeUrl()}?cursor=def"
        hub.json(treeUrl(), "[" + HubFixtures.gitEntry() + "]", headers = mapOf("Link" to "<$page2>; rel=\"next\""))
        hub.json(page2, "[" + HubFixtures.lfsEntry() + "]", headers = mapOf("link" to "<$page3>; rel=\"next\""))
        hub.json(page3, "[]")
        assertEquals(SHA256, resolver(hub).resolve(smol).sha256)
        assertEquals(listOf(revisionUrl(), treeUrl(), page2), hub.requests.map { it.url })
    }

    @Test
    fun relativeNextLinksResolveAgainstTheEndpoint() = runTest {
        val hub = FakeHubTransport()
        hub.json(revisionUrl(), revision())
        hub.json(treeUrl(), "[]", headers = mapOf("Link" to "</api/models/$REPO/tree/$COMMIT?cursor=x>; rel=\"next\""))
        hub.json("${treeUrl()}?cursor=x", "[" + HubFixtures.lfsEntry() + "]")
        assertEquals(SIZE, resolver(hub).resolve(smol).sizeBytes)
    }

    @Test
    fun nextLinksAreFoundByTheirRelationWhereverItIs() {
        val origin = UrlPolicy.originOf(HubFixtures.ENDPOINT)!!
        val next = { header: String -> nextPageUrl(header, HubFixtures.ENDPOINT, origin, smol) }
        val page = "${HubFixtures.ENDPOINT}/x?c=2"
        assertEquals(page, next("<$page>; title=\"t\"; rel=\"next\""), "rel after another parameter")
        assertEquals(page, next("<$page>; rel=\"prev next\""), "a list of relations")
        assertEquals(page, next("<$page>;REL=Next"), "relation types are case-insensitive")
        assertEquals(page, next("<${HubFixtures.ENDPOINT}/p?c=0>; rel=\"prev\", <$page>; rel=next"), "the second link")
        assertNull(next("<$page>; rel=\"nextfoo\""), "nextfoo is not next")
        assertNull(next("<$page>; rel=\"prev\"; title=\"next\""), "a title is not a relation")
        assertNull(next("<$page>; anchor=\"rel=next\""), "a quoted value is not a parameter")
        assertNull(next("<$page>; anchor=\"/other\"; rel=next"), "a link with another context is ignored")
        val other = "${HubFixtures.ENDPOINT}/wrong"
        assertEquals(page, next("<$other>; anchor=\"/other\"; rel=next, <$page>; title=t; rel=next"), "the unanchored link")
    }

    @Test
    fun failsAfter100TreePages() = runTest {
        val hub = FakeHubTransport()
        hub.json(revisionUrl(), revision())
        val pageUrl = { n: Int -> if (n == 0) treeUrl() else "${treeUrl()}?c=$n" }
        repeat(100) { n -> hub.json(pageUrl(n), "[]", headers = mapOf("Link" to "<${pageUrl(n + 1)}>; rel=\"next\"")) }
        hub.json(pageUrl(100), "[" + HubFixtures.lfsEntry() + "]")
        assertFailsWith<HuggingFaceResponseException> { resolver(hub).resolve(smol) }
        assertEquals(101, hub.requests.size, "the revision and 100 pages")
        hub.requests.clear()
        hub.routes.remove(pageUrl(99))
        hub.json(pageUrl(99), "[" + HubFixtures.lfsEntry() + "]")
        assertEquals(SHA256, resolver(hub).resolve(smol).sha256, "found on the 100th page")
    }

    @Test
    fun crossOriginNextLinkIsRejected() = runTest {
        val hub = FakeHubTransport()
        hub.json(revisionUrl(), revision())
        hub.json(treeUrl(), "[]", headers = mapOf("Link" to "<https://evil.example/api?cursor=1>; rel=\"next\""))
        assertFailsWith<HuggingFaceResponseException> { resolver(hub, token = "hf_secret").resolve(smol) }
        assertTrue(hub.requests.none { "evil" in it.url })
        val hub2 = FakeHubTransport()
        hub2.json(revisionUrl(), revision())
        hub2.json(treeUrl(), "[]", headers = mapOf("Link" to "<//evil.example/x>; rel=\"next\""))
        assertFailsWith<HuggingFaceResponseException> { resolver(hub2).resolve(smol) }
    }

    @Test
    fun missingFilesAndDirectories() = runTest {
        val e =
            assertFailsWith<HuggingFaceNotFoundException> { resolver(HubFixtures.smolVlmHub()).resolve(HuggingFaceFile(REPO, "nope.gguf")) }
        assertEquals(Kind.FILE, e.kind)
        val dir =
            assertFailsWith<HuggingFaceNotFoundException> { resolver(HubFixtures.smolVlmHub()).resolve(HuggingFaceFile(REPO, "original")) }
        assertEquals(Kind.FILE, dir.kind)
    }

    @Test
    fun tokenIsSentOnlyWhenConfigured() = runTest {
        val hub = HubFixtures.smolVlmHub()
        val r = resolver(hub, token = "hf_secret").resolve(smol)
        assertTrue(hub.requests.all { it.headers["Authorization"] == "Bearer hf_secret" && it.url.startsWith("https://huggingface.co/") })
        val withToken = resolver(hub, token = "hf_secret").downloadRequest(r, "/m/x.gguf")
        assertEquals(mapOf("Authorization" to "Bearer hf_secret"), withToken.headers)
        assertFalse("hf_secret" in withToken.toString())
        assertEquals(emptyMap(), resolver(hub).downloadRequest(r, "/m/x.gguf").headers)
        val mirror = resolver(hub, token = "hf_secret", endpoint = "https://mirror.example")
        assertEquals(emptyMap(), mirror.downloadRequest(r, "/m/x.gguf").headers, "never sent to another origin")
    }

    @Test
    fun downloadRequestCarriesUrlSizeAndDigest() = runTest {
        val r = resolver(HubFixtures.smolVlmHub()).resolve(smol)
        val request = resolver(HubFixtures.smolVlmHub()).downloadRequest(r, "/m/smol.gguf")
        assertEquals(DownloadRequest(DOWNLOAD_URL, "/m/smol.gguf", SHA256, SIZE), request)
        val cache = ModelCache("/c", FakeFileSystem())
        assertEquals("/c/$FILE", resolver(HubFixtures.smolVlmHub()).downloadRequest(r, cache).destination)
        assertEquals("/c/other.gguf", resolver(HubFixtures.smolVlmHub()).downloadRequest(r, cache, "other.gguf").destination)
    }

    @Test
    fun errorMapping() = runTest {
        suspend fun fails(reply: FakeHubTransport.Reply, onTree: Boolean = false, token: String? = null): Throwable {
            val hub = FakeHubTransport()
            if (onTree) {
                hub.json(revisionUrl(), revision())
                hub.route(treeUrl(), reply)
            } else {
                hub.route(revisionUrl(), reply)
            }
            return assertFailsWith<Exception> { resolver(hub, token = token, retries = 0).resolve(smol) }
        }
        fun code(status: Int, code: String?, body: String = "{}") =
            FakeHubTransport.Reply.json(body, status, if (code == null) emptyMap() else mapOf("X-Error-Code" to code))

        val revision = fails(code(404, "RevisionNotFound", """{"error":"Invalid rev id: no-such-branch"}"""))
        assertEquals(Kind.REVISION, (revision as HuggingFaceNotFoundException).kind)
        assertTrue("hf://" in revision.message.orEmpty())
        assertEquals(Kind.FILE, (fails(code(404, "entrynotfound"), onTree = true) as HuggingFaceNotFoundException).kind)
        assertEquals(Kind.REPOSITORY, (fails(code(404, "RepoNotFound")) as HuggingFaceNotFoundException).kind)
        assertEquals(Kind.REPOSITORY, (fails(code(404, null)) as HuggingFaceNotFoundException).kind)
        val private = fails(
            FakeHubTransport.Reply.json(
                "{}",
                401,
                mapOf(
                    "X-Error-Message" to "Invalid username or password.",
                    "WWW-Authenticate" to "Bearer",
                ),
            ),
        ) as HuggingFaceNotFoundException
        assertEquals(Kind.REPOSITORY, private.kind)
        assertTrue("pass a token" in private.message.orEmpty())
        val rejected = fails(code(401, null), token = "hf_secret") as HuggingFaceAccessException
        assertEquals(401, rejected.statusCode)
        assertFalse(rejected.gated)
        assertFalse("hf_secret" in rejected.message.orEmpty())
        val gated401 = fails(code(401, "GatedRepo")) as HuggingFaceAccessException
        assertTrue(gated401.gated)
        val gated403 = fails(code(403, "GatedRepo"), token = "t") as HuggingFaceAccessException
        assertEquals(403, gated403.statusCode)
        assertTrue(gated403.gated)
        val forbidden = fails(code(403, null)) as HuggingFaceAccessException
        assertFalse(forbidden.gated)
        val other = fails(code(410, null)) as DownloadHttpException
        assertEquals(410, other.statusCode)
        assertFalse('?' in other.url)
        assertTrue(fails(code(500, null)) is DownloadTransportException)
        assertTrue(fails(code(429, null)) is DownloadTransportException)
        assertTrue(fails(code(408, null)) is DownloadTransportException)
        val unavailable = fails(code(503, null)) as DownloadTransportException
        assertEquals("HTTP 503 for ${revisionUrl().substringBefore('?')}", unavailable.message)
    }

    @Test
    fun maskedDigestOfAGatedRepoIsAnAccessError() = runTest {
        val hub = FakeHubTransport()
        hub.json(revisionUrl(repo = "meta-llama/Llama-3.2-1B"), revision(repo = "meta-llama/Llama-3.2-1B", gated = "\"manual\""))
        hub.json(
            treeUrl(repo = "meta-llama/Llama-3.2-1B"),
            "[" + HubFixtures.lfsEntry(path = "model.gguf", sha256 = HubFixtures.MASKED) + "]",
        )
        val e =
            assertFailsWith<HuggingFaceAccessException> { resolver(hub).resolve(HuggingFaceFile("meta-llama/Llama-3.2-1B", "model.gguf")) }
        assertTrue(e.gated)
        assertEquals(403, e.statusCode)
        val ungated = FakeHubTransport()
        ungated.json(revisionUrl(), revision())
        ungated.json(treeUrl(), "[" + HubFixtures.lfsEntry(sha256 = HubFixtures.MASKED) + "]")
        assertFailsWith<HuggingFaceResponseException> { resolver(ungated).resolve(smol) }
    }

    @Test
    fun malformedResponses() = runTest {
        suspend fun fails(revisionBody: String, treeBody: String = HubFixtures.rootTree) {
            val hub = FakeHubTransport()
            hub.json(revisionUrl(), revisionBody)
            hub.json(treeUrl(), treeBody)
            assertFailsWith<HuggingFaceResponseException>(revisionBody + treeBody) { resolver(hub).resolve(smol) }
        }
        fails(revision().dropLast(5))
        fails("[]")
        fails("""{"sha":12}""")
        fails(revision(sha = COMMIT.dropLast(1)))
        fails(revision(sha = COMMIT.uppercase()))
        fails(revision(gated = "1"))
        fails(revision(), "{}")
        fails(revision(), "[1]")
        fails(revision(), HubFixtures.rootTree.dropLast(1))
        fails(revision(), "[" + HubFixtures.lfsEntry(size = -1, lfsSize = -1) + "]")
        fails(revision(), "[" + HubFixtures.lfsEntry(lfsSize = SIZE + 1) + "]")
        fails(revision(), "[" + HubFixtures.lfsEntry(oid = "xyz") + "]")
        fails(revision(), "[" + HubFixtures.lfsEntry().replace("\"size\":$SIZE,\"lfs\"", "\"size\":\"big\",\"lfs\"") + "]")
        fails(revision(), """[{"type":"file","oid":"${HubFixtures.BLOB}","size":1,"lfs":"x","path":"$FILE"}]""")
        fails(revision(), """[{"type":"file","oid":"${HubFixtures.BLOB}","size":1,"lfs":{},"path":"$FILE"}]""")
    }

    @Test
    fun gatedFieldVariants() = runTest {
        for (gated in listOf("false", "true", "\"auto\"", "\"manual\"", "null")) {
            val hub = FakeHubTransport()
            hub.json(revisionUrl(), revision(gated = gated))
            hub.json(treeUrl(), HubFixtures.rootTree)
            assertEquals(SHA256, resolver(hub).resolve(smol).sha256, gated)
        }
    }

    @Test
    fun retriesWithExponentialBackoff() = runTest {
        val hub = FakeHubTransport()
        hub.route(revisionUrl(), FakeHubTransport.Fail, FakeHubTransport.Reply(503), FakeHubTransport.Reply.json(revision()))
        hub.route(treeUrl(), FakeHubTransport.Reply(429), FakeHubTransport.Reply.json(HubFixtures.rootTree))
        val start = testScheduler.currentTime
        assertEquals(SHA256, resolver(hub).resolve(smol).sha256)
        assertEquals(5, hub.requests.size)
        // 100 + 200 for the revision, 100 for the tree (the failure count is per request).
        assertEquals(400L, testScheduler.currentTime - start)
    }

    @Test
    fun givesUpAfterMaxRetries() = runTest {
        val hub = FakeHubTransport()
        hub.route(revisionUrl(), FakeHubTransport.Fail)
        val start = testScheduler.currentTime
        assertFailsWith<DownloadTransportException> { resolver(hub, retries = 2).resolve(smol) }
        assertEquals(3, hub.requests.size)
        assertEquals(300L, testScheduler.currentTime - start)
        val none = FakeHubTransport()
        none.route(revisionUrl(), FakeHubTransport.Reply(502))
        assertFailsWith<DownloadTransportException> { resolver(none, retries = 0).resolve(smol) }
        assertEquals(1, none.requests.size)
    }

    @Test
    fun bodiesAreCappedAt8MiB() = runTest {
        val hub = FakeHubTransport()
        hub.json(revisionUrl(), revision())
        val big = "[" + " ".repeat(8 * 1024 * 1024) + "]"
        hub.json(treeUrl(), big)
        assertFailsWith<HuggingFaceResponseException> { resolver(hub).resolve(smol) }
        val fits = FakeHubTransport()
        fits.json(revisionUrl(), revision())
        fits.json(treeUrl(), "[" + HubFixtures.lfsEntry() + " ".repeat(8 * 1024 * 1024 - 2 - HubFixtures.lfsEntry().length) + "]")
        assertEquals(SHA256, resolver(fits).resolve(smol).sha256)
    }

    @Test
    fun constructorValidation() = runTest {
        val hub = FakeHubTransport()
        assertEquals("https://hub.example:8443", resolver(hub, endpoint = "https://hub.example:8443/").endpoint)
        assertEquals("https://[::1]", resolver(hub, endpoint = "https://[::1]").endpoint)
        listOf("http://huggingface.co", "https://huggingface.co/api", "https://h?x", "https://", "huggingface.co", "https://h#f").forEach {
            assertFailsWith<IllegalArgumentException>(it) { resolver(hub, endpoint = it) }
        }
        listOf("", " ", " t", "t ", "a\r\nX-Evil: 1", "a\u0000").forEach {
            assertFailsWith<IllegalArgumentException>(it) { resolver(hub, token = it) }
        }
        assertFailsWith<IllegalArgumentException> { resolver(hub, retries = -1) }
    }

    @Test
    fun toStringNeverShowsTheToken() = runTest {
        val hub = FakeHubTransport()
        assertEquals(
            "HuggingFaceResolver(endpoint=https://huggingface.co, token=<redacted>)",
            resolver(hub, token = "hf_secret").toString(),
        )
        assertEquals("HuggingFaceResolver(endpoint=https://huggingface.co)", resolver(hub).toString())
    }

    @Test
    fun resolvedValidation() {
        val ok = ResolvedHuggingFaceFile(HuggingFaceFile(REPO, FILE), COMMIT, 1, null, HubFixtures.BLOB, DOWNLOAD_URL)
        assertFalse(ok.fromCache)
        assertFailsWith<IllegalArgumentException> { ok.copy(commitSha = "x") }
        assertFailsWith<IllegalArgumentException> { ok.copy(sizeBytes = -1) }
        assertFailsWith<IllegalArgumentException> { ok.copy(sha256 = SHA256.uppercase()) }
        assertFailsWith<IllegalArgumentException> { ok.copy(gitBlobSha1 = "x") }
    }

    /** [body] announced with its full length, but cut in half by the connection. */
    private fun truncated(body: String, headers: Map<String, String> = emptyMap()) = body.encodeToByteArray().let {
        FakeHubTransport.Reply(200, mapOf("Content-Length" to it.size.toString()) + headers, it.copyOf(it.size / 2))
    }

    @Test
    fun aTruncatedBodyIsRetried() = runTest {
        val hub = FakeHubTransport()
        hub.route(revisionUrl(), truncated(revision()), FakeHubTransport.Reply.json(revision()))
        hub.json(treeUrl(), HubFixtures.rootTree)
        assertEquals(COMMIT, resolver(hub).resolve(smol).commitSha)
        assertEquals(3, hub.requests.size)

        val alwaysCut = FakeHubTransport().apply { route(revisionUrl(), truncated(revision())) }
        assertFailsWith<DownloadTransportException> { resolver(alwaysCut, retries = 1).resolve(smol) }
        assertEquals(2, alwaysCut.requests.size)
    }

    @Test
    fun theLengthOfADecodedBodyIsNotCompared() = runTest {
        // Content-Length counts the encoded bytes, which can be more than a transport that decodes the body delivers.
        val body = revision().encodeToByteArray()
        val headers = mapOf("Content-Length" to (body.size + 20).toString(), "Content-Encoding" to "gzip")
        val hub = HubFixtures.smolVlmHub().apply { routes.getValue(revisionUrl()).clear() }
        hub.route(revisionUrl(), FakeHubTransport.Reply(200, headers, body))
        assertEquals(COMMIT, resolver(hub).resolve(smol).commitSha)
    }
}
