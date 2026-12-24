package com.donfuldauer.kggml.models

import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URI
import java.net.URISyntaxException

/**
 * [HttpTransport] on `java.net.HttpURLConnection` (no third-party HTTP stack). Blocking; [ModelDownloader] calls it
 * on [modelIoDispatcher]. Redirects (301, 302, 303, 307, 308) are followed up to 20 times, HTTP to HTTPS included,
 * but a redirect from HTTPS to plain HTTP fails with [DownloadProtocolException], and request headers other than
 * `Range` are dropped when a redirect leaves the original origin (scheme, host, port).
 */
public class UrlConnectionHttpTransport(
    private val connectTimeoutMillis: Int = 15_000,
    private val readTimeoutMillis: Int = 30_000,
) : HttpTransport {
    override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
        var currentUrl = url
        var currentHeaders = headers
        var redirects = 0
        while (true) {
            val connection = open(currentUrl, currentHeaders)
            val status = try {
                connection.responseCode
            } catch (e: IOException) {
                connection.disconnect()
                throw DownloadTransportException("no response from ${UrlPolicy.redact(currentUrl)}: ${e.message}", e)
            }
            val location = connection.getHeaderField("Location")
            if (status !in UrlPolicy.REDIRECT_STATUSES || location == null) {
                return respond(connection, currentUrl, status, handle)
            }
            connection.disconnect()
            if (++redirects > UrlPolicy.MAX_REDIRECTS) {
                throw DownloadProtocolException("too many redirects (more than ${UrlPolicy.MAX_REDIRECTS}) from ${UrlPolicy.redact(url)}")
            }
            val next = resolve(currentUrl, location)
            UrlPolicy.redirectError(currentUrl, next)?.let { throw DownloadProtocolException(it) }
            currentHeaders = UrlPolicy.headersForRedirect(currentHeaders, currentUrl, next)
            currentUrl = next
        }
    }

    private fun open(url: String, headers: Map<String, String>): HttpURLConnection = try {
        (URI(url).toURL().openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = connectTimeoutMillis
            readTimeout = readTimeoutMillis
            // Redirects are followed by get(), which enforces UrlPolicy on every hop.
            instanceFollowRedirects = false
            // Byte offsets must refer to the stored representation, not a gzip-decoded stream.
            setRequestProperty("Accept-Encoding", "identity")
            headers.forEach { (k, v) -> setHeader(k, v) }
            connect()
        }
    } catch (e: IOException) {
        throw DownloadTransportException("cannot connect to ${UrlPolicy.redact(url)}: ${e.message}", e)
    } catch (e: URISyntaxException) {
        // The reason only: the exception's message repeats the whole URL, credentials included.
        throw DownloadProtocolException("invalid URL ${UrlPolicy.redact(url)}: ${e.reason}")
    } catch (e: IllegalArgumentException) {
        throw DownloadProtocolException("invalid URL ${UrlPolicy.redact(url)}: ${e.message}")
    }

    private fun HttpURLConnection.setHeader(name: String, value: String) = try {
        setRequestProperty(name, value)
    } catch (_: IllegalArgumentException) {
        // Neither the message nor the cause: both repeat the value, which can be a credential.
        throw DownloadProtocolException("invalid request header '$name': illegal characters in its name or value")
    }

    private fun resolve(base: String, location: String): String = try {
        val baseUri = URI(base)
        // URI.resolve drops the separator for a base without a path ("http://h" + "x" -> "http://hx").
        val root = if (baseUri.rawPath.isNullOrEmpty()) URI("${baseUri.scheme}://${baseUri.rawAuthority}/") else baseUri
        root.resolve(URI(location.trim())).toString()
    } catch (e: URISyntaxException) {
        // The reason only: the exception's message repeats the whole Location.
        throw DownloadProtocolException(
            "invalid redirect Location '${UrlPolicy.redact(location)}' from ${UrlPolicy.redact(base)}: ${e.reason}",
        )
    } catch (e: IllegalArgumentException) {
        throw DownloadProtocolException(
            "invalid redirect Location '${UrlPolicy.redact(location)}' from ${UrlPolicy.redact(base)}: ${e.message}",
        )
    }

    private suspend fun <T> respond(
        connection: HttpURLConnection,
        url: String,
        status: Int,
        handle: suspend (HttpResponse) -> T,
    ): T {
        try {
            val stream: InputStream? = try {
                if (status >= 400) connection.errorStream else connection.inputStream
            } catch (e: IOException) {
                throw DownloadTransportException("cannot read ${UrlPolicy.redact(url)}: ${e.message}", e)
            }
            return stream.use { input ->
                handle(
                    object : HttpResponse {
                        override val statusCode: Int = status

                        override fun header(name: String): String? = connection.getHeaderField(name)

                        override suspend fun read(buffer: ByteArray): Int = try {
                            input?.read(buffer) ?: -1
                        } catch (e: IOException) {
                            throw DownloadTransportException("read from ${UrlPolicy.redact(url)} failed: ${e.message}", e)
                        }
                    },
                )
            }
        } finally {
            connection.disconnect()
        }
    }
}
