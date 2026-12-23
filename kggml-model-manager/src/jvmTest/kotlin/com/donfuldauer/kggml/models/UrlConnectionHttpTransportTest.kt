package com.donfuldauer.kggml.models

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import com.sun.net.httpserver.HttpsConfigurator
import com.sun.net.httpserver.HttpsServer
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.nio.file.Files
import java.security.KeyStore
import java.util.concurrent.ConcurrentHashMap
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.KeyManagerFactory
import javax.net.ssl.SSLContext
import javax.net.ssl.TrustManagerFactory
import kotlin.concurrent.thread
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlinx.coroutines.runBlocking

/** [UrlConnectionHttpTransport] against local servers on 127.0.0.1 (no external network). */
class UrlConnectionHttpTransportTest {
    private val body = ByteArray(1000) { (it * 13 + 5).toByte() }
    private lateinit var server: HttpServer
    private val rawServers = ArrayList<ServerSocket>()

    /** Request headers of the last request, keyed by lowercase name. */
    private val lastRequest = ConcurrentHashMap<String, String>()

    private val transport = UrlConnectionHttpTransport(connectTimeoutMillis = 5_000, readTimeoutMillis = 5_000)

    @BeforeTest
    fun start() {
        server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/file") { ex ->
            record(ex)
            val range = ex.requestHeaders.getFirst("Range")?.let { Regex("""bytes=(\d+)-(\d+)""").matchEntire(it) }
            ex.responseHeaders.add("X-Custom", "v1")
            if (range == null) {
                ex.sendResponseHeaders(200, body.size.toLong())
                ex.responseBody.use { it.write(body) }
            } else {
                val first = range.groupValues[1].toInt()
                val last = minOf(range.groupValues[2].toInt(), body.size - 1)
                ex.responseHeaders.add("Content-Range", "bytes $first-$last/${body.size}")
                ex.sendResponseHeaders(206, (last - first + 1).toLong())
                ex.responseBody.use { it.write(body, first, last - first + 1) }
            }
        }
        server.createContext("/denied") { ex ->
            record(ex)
            val text = "access denied".encodeToByteArray()
            ex.sendResponseHeaders(403, text.size.toLong())
            ex.responseBody.use { it.write(text) }
        }
        server.createContext("/missing") { ex ->
            record(ex)
            ex.sendResponseHeaders(404, -1)
            ex.close()
        }
        server.createContext("/unavailable") { ex ->
            ex.responseHeaders.add("Retry-After", "7")
            ex.sendResponseHeaders(503, -1)
            ex.close()
        }
        server.createContext("/moved") { ex ->
            ex.responseHeaders.add("Location", "/file")
            ex.sendResponseHeaders(302, -1)
            ex.close()
        }
        server.createContext("/loop") { ex ->
            ex.responseHeaders.add("Location", "/loop")
            ex.sendResponseHeaders(307, -1)
            ex.close()
        }
        server.createContext("/elsewhere") { ex ->
            // Another port is another origin.
            ex.responseHeaders.add("Location", "http://127.0.0.1:${otherServer.address.port}/file")
            ex.sendResponseHeaders(301, -1)
            ex.close()
        }
        server.createContext("/no-location") { ex ->
            ex.sendResponseHeaders(302, -1)
            ex.close()
        }
        server.start()
        otherServer = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        otherServer.createContext("/file") { ex ->
            otherRequest.clear()
            ex.requestHeaders.forEach { (k, v) -> otherRequest[k.lowercase()] = v.joinToString(",") }
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        otherServer.start()
    }

    @AfterTest
    fun stop() {
        server.stop(0)
        otherServer.stop(0)
        rawServers.forEach { it.close() }
    }

    private lateinit var otherServer: HttpServer

    /** Request headers of the last request to [otherServer], keyed by lowercase name. */
    private val otherRequest = ConcurrentHashMap<String, String>()

    private fun record(ex: HttpExchange) {
        lastRequest.clear()
        ex.requestHeaders.forEach { (k, v) -> lastRequest[k.lowercase()] = v.joinToString(",") }
    }

    private fun url(path: String) = "http://127.0.0.1:${server.address.port}$path"

    private suspend fun HttpResponse.readAll(bufferSize: Int = 64): ByteArray {
        val out = ByteArrayOutputStream()
        val buffer = ByteArray(bufferSize)
        while (true) {
            val n = read(buffer)
            if (n < 0) break
            out.write(buffer, 0, n)
        }
        return out.toByteArray()
    }

    /** A raw TCP server that reads each request's headers, writes [response] (if any) and closes the connection. */
    private fun rawServer(response: ByteArray?): Int {
        val socket = ServerSocket(0, 50, InetAddress.getLoopbackAddress())
        rawServers += socket
        thread(isDaemon = true) {
            while (true) {
                val client = try {
                    socket.accept()
                } catch (_: IOException) {
                    break
                }
                client.use {
                    val reader = it.getInputStream().bufferedReader(Charsets.ISO_8859_1)
                    while (true) {
                        val line = reader.readLine() ?: break
                        if (line.isEmpty()) break
                    }
                    if (response != null) {
                        it.getOutputStream().write(response)
                        it.getOutputStream().flush()
                    }
                }
            }
        }
        return socket.localPort
    }

    @Test
    fun fullGetReturnsStatusHeadersAndBody() = runBlocking {
        val (status, bytes) = transport.get(url("/file"), mapOf("Authorization" to "Bearer t")) { r ->
            assertEquals("1000", r.header("Content-Length"))
            assertEquals("1000", r.header("content-length"), "header names are case-insensitive")
            assertEquals("v1", r.header("X-CUSTOM"))
            assertNull(r.header("X-Not-Sent"))
            r.statusCode to r.readAll()
        }
        assertEquals(200, status)
        assertContentEquals(body, bytes)
        assertEquals("Bearer t", lastRequest["authorization"])
        // Byte offsets must refer to the stored bytes, so compression is refused.
        assertEquals("identity", lastRequest["accept-encoding"])
        assertNull(lastRequest["range"])
    }

    @Test
    fun rangeRequestReturnsPartialContent() = runBlocking {
        transport.get(url("/file"), mapOf("Range" to "bytes=100-299")) { r ->
            assertEquals(206, r.statusCode)
            assertEquals("bytes 100-299/1000", r.header("Content-Range"))
            assertContentEquals(body.copyOfRange(100, 300), r.readAll(bufferSize = 7))
        }
        assertEquals("bytes=100-299", lastRequest["range"])
    }

    @Test
    fun errorStatusesExposeTheErrorBody() = runBlocking {
        transport.get(url("/denied"), emptyMap()) { r ->
            assertEquals(403, r.statusCode)
            assertEquals("access denied", r.readAll().decodeToString())
        }
        transport.get(url("/missing"), emptyMap()) { r ->
            assertEquals(404, r.statusCode)
            assertEquals(-1, r.read(ByteArray(16)), "no error body reads as end of body")
        }
        transport.get(url("/unavailable"), emptyMap()) { r ->
            assertEquals(503, r.statusCode)
            assertEquals("7", r.header("Retry-After"))
        }
    }

    @Test
    fun redirectsAreFollowed() = runBlocking {
        val bytes = transport.get(url("/moved"), emptyMap()) { r ->
            assertEquals(200, r.statusCode)
            r.readAll()
        }
        assertContentEquals(body, bytes)
    }

    @Test
    fun sameOriginRedirectKeepsHeaders() = runBlocking {
        transport.get(url("/moved"), mapOf("Authorization" to "Bearer t", "Range" to "bytes=0-9")) { r ->
            assertEquals(206, r.statusCode)
        }
        assertEquals("Bearer t", lastRequest["authorization"])
        assertEquals("bytes=0-9", lastRequest["range"])
    }

    @Test
    fun crossOriginRedirectDropsCallerHeadersButKeepsRange() = runBlocking {
        val headers = mapOf("Authorization" to "Bearer t", "X-Api-Key" to "k", "Range" to "bytes=0-9")
        transport.get(url("/elsewhere"), headers) { r -> assertEquals(200, r.statusCode) }
        assertNull(otherRequest["authorization"], "credentials must not reach another origin")
        assertNull(otherRequest["x-api-key"])
        assertEquals("bytes=0-9", otherRequest["range"])
    }

    @Test
    fun redirectLoopsFail() = runBlocking {
        val e = assertFailsWith<DownloadProtocolException> { transport.get(url("/loop"), emptyMap()) { it.statusCode } }
        assertTrue(e.message!!.startsWith("too many redirects"), e.message)
    }

    @Test
    fun redirectWithoutLocationIsReturned() = runBlocking {
        assertEquals(302, transport.get(url("/no-location"), emptyMap()) { it.statusCode })
    }

    @Test
    fun httpsToHttpRedirectIsRefused() = runBlocking {
        withHttpsServer({ ex ->
            ex.responseHeaders.add("Location", url("/file"))
            ex.sendResponseHeaders(302, -1)
            ex.close()
        }) { httpsUrl ->
            val e = assertFailsWith<DownloadProtocolException> {
                transport.get(httpsUrl, mapOf("Authorization" to "Bearer t")) { it.statusCode }
            }
            assertTrue(e.message!!.startsWith("refused redirect from HTTPS to plain HTTP"), e.message)
            assertTrue(lastRequest.isEmpty(), "the plain HTTP target must never be contacted")

            // The downloader surfaces the refusal as a non-retried protocol failure.
            val dir = Files.createTempDirectory("kggml-redirect").toFile()
            try {
                val downloader = ModelDownloader(maxRetries = 3, initialRetryDelay = 1.milliseconds)
                assertFailsWith<DownloadProtocolException> {
                    downloader.downloadTo(DownloadRequest(httpsUrl, File(dir, "m.bin").path))
                }
                assertTrue(lastRequest.isEmpty())
            } finally {
                dir.deleteRecursively()
            }
        }
    }

    @Test
    fun httpsDownloadsWork() = runBlocking {
        withHttpsServer({ ex ->
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }) { httpsUrl ->
            assertContentEquals(body, transport.get(httpsUrl, emptyMap()) { it.readAll() })
        }
    }

    /**
     * Runs [block] with an HTTPS server on 127.0.0.1 answering every request with [handler]. Its self-signed
     * certificate (made with the JDK's `keytool`) is trusted through the default `HttpsURLConnection` socket factory
     * for the duration of [block].
     */
    private suspend fun withHttpsServer(handler: (HttpExchange) -> Unit, block: suspend (String) -> Unit) {
        val dir = Files.createTempDirectory("kggml-tls").toFile()
        val password = "changeit".toCharArray()
        val previous = HttpsURLConnection.getDefaultSSLSocketFactory()
        var https: HttpsServer? = null
        try {
            val keyStoreFile = File(dir, "server.p12")
            val keytool = File(System.getProperty("java.home"), "bin/keytool").path
            val process = ProcessBuilder(
                keytool, "-genkeypair", "-alias", "server", "-keyalg", "EC", "-groupname", "secp256r1",
                "-dname", "CN=127.0.0.1", "-ext", "SAN=ip:127.0.0.1", "-validity", "2",
                "-keystore", keyStoreFile.path, "-storetype", "PKCS12",
                "-storepass", String(password), "-keypass", String(password),
            ).redirectErrorStream(true).start()
            val output = process.inputStream.bufferedReader().readText()
            assertEquals(0, process.waitFor(), "keytool failed: $output")
            val keyStore = KeyStore.getInstance("PKCS12").apply { keyStoreFile.inputStream().use { load(it, password) } }
            val trustStore = KeyStore.getInstance(KeyStore.getDefaultType()).apply {
                load(null, null)
                setCertificateEntry("server", keyStore.getCertificate("server"))
            }
            val keys = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm()).apply { init(keyStore, password) }
            val trust = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm()).apply { init(trustStore) }
            val context = SSLContext.getInstance("TLS").apply { init(keys.keyManagers, trust.trustManagers, null) }
            https = HttpsServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
                httpsConfigurator = HttpsConfigurator(context)
                createContext("/") { handler(it) }
                start()
            }
            HttpsURLConnection.setDefaultSSLSocketFactory(context.socketFactory)
            lastRequest.clear()
            block("https://127.0.0.1:${https.address.port}/model.bin")
        } finally {
            HttpsURLConnection.setDefaultSSLSocketFactory(previous)
            https?.stop(0)
            dir.deleteRecursively()
        }
    }

    @Test
    fun handlerResultAndExceptionsPassThrough() = runBlocking {
        assertEquals("done", transport.get(url("/file"), emptyMap()) { "done" })
        val e = assertFailsWith<IllegalStateException> {
            transport.get(url("/file"), emptyMap()) { throw IllegalStateException("from handler") }
        }
        assertEquals("from handler", e.message)
    }

    @Test
    fun connectionRefusedIsATransportError() = runBlocking {
        val port = ServerSocket(0, 1, InetAddress.getLoopbackAddress()).use { it.localPort }
        val target = "http://127.0.0.1:$port/x"
        val e = assertFailsWith<DownloadTransportException> { transport.get(target, emptyMap()) { it.statusCode } }
        assertTrue(e.message!!.startsWith("cannot connect to $target"), e.message)
        assertTrue(e.cause is IOException)
    }

    @Test
    fun errorsDoNotRevealQueriesOrUserinfo() = runBlocking {
        // A presigned redirect target (the signature is a credential) on a port nothing listens on.
        val port = ServerSocket(0, 1, InetAddress.getLoopbackAddress()).use { it.localPort }
        server.createContext("/presigned") { ex ->
            ex.responseHeaders.add("Location", "http://127.0.0.1:$port/p?X-Amz-Signature=SECRETSIG#frag")
            ex.sendResponseHeaders(302, -1)
            ex.close()
        }
        val redirected = assertFailsWith<DownloadTransportException> {
            transport.get("http://127.0.0.1:${server.address.port}/presigned", emptyMap()) { it.statusCode }
        }
        assertEquals("cannot connect to http://127.0.0.1:$port/p", redirected.message!!.substringBefore(": "))
        val direct = assertFailsWith<DownloadTransportException> {
            transport.get("http://user:SECRETPW@127.0.0.1:$port/q?token=SECRETTOKEN", emptyMap()) { it.statusCode }
        }
        assertTrue(direct.message!!.startsWith("cannot connect to http://127.0.0.1:$port/q:"), direct.message)
        for (e in listOf(redirected, direct)) assertFalse(Regex("SECRET|#frag").containsMatchIn(e.message!!), e.message)
    }

    @Test
    fun malformedUrlErrorsDoNotRevealQueriesOrUserinfo() = runBlocking {
        // URISyntaxException's message repeats the whole input: only its reason may be used.
        val malformed = assertFailsWith<DownloadProtocolException> {
            transport.get("https://user:SECRETPW@example.com/bad path?token=SECRETTOKEN#frag", emptyMap()) { 0 }
        }
        assertEquals("invalid URL https://example.com/bad path: Illegal character in path", malformed.message)
        // A malformed scheme-relative Location: its userinfo is removed too.
        server.createContext("/scheme-relative") { ex ->
            ex.responseHeaders.add("Location", "//user:SECRETPW@127.0.0.1/bad path?sig=SECRETSIG")
            ex.sendResponseHeaders(302, -1)
            ex.close()
        }
        val redirect = assertFailsWith<DownloadProtocolException> {
            transport.get(url("/scheme-relative"), emptyMap()) { it.statusCode }
        }
        assertTrue(redirect.message!!.startsWith("invalid redirect Location '//127.0.0.1/bad path'"), redirect.message)
        // ... also when its path contains "://".
        server.createContext("/scheme-relative-colon") { ex ->
            ex.responseHeaders.add("Location", "//user:SECRETPW@127.0.0.1/bad path://other?sig=SECRETSIG")
            ex.sendResponseHeaders(302, -1)
            ex.close()
        }
        val colon = assertFailsWith<DownloadProtocolException> {
            transport.get(url("/scheme-relative-colon"), emptyMap()) { it.statusCode }
        }
        assertTrue(colon.message!!.startsWith("invalid redirect Location '//127.0.0.1/bad path://other'"), colon.message)
        for (e in listOf(malformed, redirect, colon)) assertFalse(Regex("SECRET|#frag").containsMatchIn(e.message!!), e.message)
    }

    @Test
    fun malformedUrlsAreProtocolErrors() = runBlocking {
        // URISyntaxException: a space in the host.
        val spaced = assertFailsWith<DownloadProtocolException> { transport.get("http://bad host/x", emptyMap()) { 0 } }
        assertTrue(spaced.message!!.startsWith("invalid URL http://bad host/x"), spaced.message)
        // IllegalArgumentException: a relative URI cannot be turned into a URL.
        val relative = assertFailsWith<DownloadProtocolException> { transport.get("models/a.gguf", emptyMap()) { 0 } }
        assertTrue(relative.message!!.startsWith("invalid URL models/a.gguf"), relative.message)
    }

    @Test
    fun connectionClosedBeforeAnyResponseIsATransportError() = runBlocking {
        val target = "http://127.0.0.1:${rawServer(response = null)}/x"
        val e = assertFailsWith<DownloadTransportException> { transport.get(target, emptyMap()) { it.statusCode } }
        assertTrue(e.message!!.startsWith("no response from $target"), e.message)
    }

    @Test
    fun bodyCutOffMidStreamIsATransportError() = runBlocking {
        // Chunked body whose connection closes before the terminating zero-length chunk.
        val response = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n".encodeToByteArray()
        val target = "http://127.0.0.1:${rawServer(response)}/x"
        transport.get(target, emptyMap()) { r ->
            assertEquals(200, r.statusCode)
            val e = assertFailsWith<DownloadTransportException> { r.readAll() }
            assertTrue(e.message!!.startsWith("read from $target failed"), e.message)
        }
    }

    @Test
    fun defaultTransportIsUrlConnection() {
        assertTrue(defaultHttpTransport() is UrlConnectionHttpTransport)
    }

    @Test
    fun anInvalidHeaderValueIsNotRepeatedInTheError() = runBlocking {
        val e = assertFailsWith<DownloadProtocolException> {
            transport.get("http://127.0.0.1:9/m", mapOf("Authorization" to "Bearer hf_secret\n")) { 0 }
        }
        assertEquals("invalid request header 'Authorization': illegal characters in its name or value", e.message)
    }
}
