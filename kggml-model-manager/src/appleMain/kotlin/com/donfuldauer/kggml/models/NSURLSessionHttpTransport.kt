package com.donfuldauer.kggml.models

import kotlin.concurrent.atomics.AtomicReference
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.suspendCancellableCoroutine
import platform.Foundation.NSData
import platform.Foundation.NSHTTPURLResponse
import platform.Foundation.NSMutableURLRequest
import platform.Foundation.NSSelectorFromString
import platform.Foundation.NSURL
import platform.Foundation.NSURLRequest
import platform.Foundation.NSURLRequestReloadIgnoringLocalCacheData
import platform.Foundation.NSURLSession
import platform.Foundation.NSURLSessionTask
import platform.Foundation.NSURLSessionTaskDelegateProtocol
import platform.Foundation.dataTaskWithRequest
import platform.Foundation.setValue
import platform.darwin.NSObject
import platform.posix.memcpy

/**
 * [HttpTransport] on `NSURLSession`. Each request (one Range chunk) is buffered in memory, so keep
 * [ModelDownloader]'s chunk size moderate (the default 8 MiB). Cancelling the coroutine cancels the task.
 *
 * Redirects are followed by the session, but a redirect from HTTPS to plain HTTP fails with
 * [DownloadProtocolException], and request headers other than `Range` are removed when a redirect leaves the original
 * origin (scheme, host, port); on the same origin they are all sent again, `Authorization` included, which
 * `NSURLSession` drops from every redirect by itself. All of this is applied before the redirected request is sent,
 * through a task delegate (iOS 15 / macOS 12 and later, keeping [session]'s own delegate for everything else); on
 * older systems the downgrade is still refused, from the final response, App Transport Security blocks plain HTTP by
 * default, and a redirected request goes out without `Authorization`.
 */
@OptIn(ExperimentalForeignApi::class)
public class NSURLSessionHttpTransport(
    private val session: NSURLSession = NSURLSession.sharedSession,
    private val timeoutSeconds: Double = 30.0,
) : HttpTransport {
    private class Result(val status: Int, val response: NSHTTPURLResponse, val body: ByteArray)

    override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
        val nsUrl = NSURL.URLWithString(url) ?: throw DownloadProtocolException("invalid URL ${UrlPolicy.redact(url)}")
        val request = NSMutableURLRequest(
            uRL = nsUrl,
            // Never serve a Range chunk from the URL cache; GET is the default method.
            cachePolicy = NSURLRequestReloadIgnoringLocalCacheData,
            timeoutInterval = timeoutSeconds,
        ).apply {
            setValue("identity", forHTTPHeaderField = "Accept-Encoding")
            headers.forEach { (k, v) -> setValue(v, forHTTPHeaderField = k) }
        }
        val guard = RedirectGuard(headers)
        val result = suspendCancellableCoroutine<Result> { cont ->
            val task = session.dataTaskWithRequest(request) { data, response, error ->
                // Before iOS 15 / macOS 12 there is no task delegate: check where the redirects ended instead.
                val refusal = guard.refusal.load()
                    ?: (response as? NSHTTPURLResponse)?.URL?.absoluteString?.let { UrlPolicy.redirectError(url, it) }
                when {
                    refusal != null -> cont.resumeWithException(DownloadProtocolException(refusal))
                    error != null -> cont.resumeWithException(
                        DownloadTransportException("request to ${UrlPolicy.redact(url)} failed: ${error.localizedDescription}"),
                    )
                    response !is NSHTTPURLResponse -> cont.resumeWithException(
                        DownloadTransportException("no HTTP response from ${UrlPolicy.redact(url)}"),
                    )
                    else -> cont.resume(Result(response.statusCode.toInt(), response, data.toByteArray()))
                }
            }
            if (task.respondsToSelector(NSSelectorFromString("setDelegate:"))) task.delegate = guard
            cont.invokeOnCancellation { task.cancel() }
            task.resume()
        }
        var offset = 0
        return handle(
            object : HttpResponse {
                override val statusCode: Int = result.status

                override fun header(name: String): String? = result.response.valueForHTTPHeaderField(name)

                override suspend fun read(buffer: ByteArray): Int {
                    if (offset >= result.body.size) return -1
                    val n = minOf(buffer.size, result.body.size - offset)
                    result.body.copyInto(buffer, 0, offset, offset + n)
                    offset += n
                    return n
                }
            },
        )
    }

    private fun NSData?.toByteArray(): ByteArray {
        val data = this ?: return ByteArray(0)
        val length = data.length.toInt()
        if (length == 0) return ByteArray(0)
        return ByteArray(length).also { bytes ->
            bytes.usePinned { memcpy(it.addressOf(0), data.bytes, data.length) }
        }
    }
}

/**
 * Applies [UrlPolicy] to each redirect before it is sent: refuses an HTTPS -> HTTP downgrade (the task then
 * completes with the redirect response and [refusal] set) and gives the redirected request exactly the caller's
 * headers that may go there. Headers dropped on a change of origin stay dropped on every later redirect, also back to
 * the first origin, as in the JVM transport. One guard serves one task, whose redirects arrive one after another;
 * delegate calls and the completion handler run on the session's delegate queue.
 */
@OptIn(ExperimentalForeignApi::class)
internal class RedirectGuard(private val headers: Map<String, String>) :
    NSObject(),
    NSURLSessionTaskDelegateProtocol {
    val refusal = AtomicReference<String?>(null)

    /** The caller's headers that every redirect so far allowed. */
    private val allowed = AtomicReference(headers)

    override fun URLSession(
        session: NSURLSession,
        task: NSURLSessionTask,
        willPerformHTTPRedirection: NSHTTPURLResponse,
        newRequest: NSURLRequest,
        completionHandler: (NSURLRequest?) -> Unit,
    ) {
        val from = willPerformHTTPRedirection.URL?.absoluteString ?: task.currentRequest?.URL?.absoluteString ?: ""
        val to = newRequest.URL?.absoluteString ?: ""
        val error = UrlPolicy.redirectError(from, to)
        if (error != null) {
            refusal.store(error)
            completionHandler(null)
            return
        }
        val kept = UrlPolicy.headersForRedirect(allowed.load(), from, to)
        allowed.store(kept)
        // Set every header explicitly instead of trusting newRequest: NSURLSession leaves Authorization out of it.
        val redirected = newRequest.mutableCopy() as NSMutableURLRequest
        headers.keys.forEach { redirected.setValue(kept[it], forHTTPHeaderField = it) }
        completionHandler(redirected)
    }
}
