package com.donfuldauer.kggml.models

import kotlin.concurrent.atomics.AtomicReference
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.channels.Channel
import platform.Foundation.NSData
import platform.Foundation.NSError
import platform.Foundation.NSHTTPURLResponse
import platform.Foundation.NSMutableURLRequest
import platform.Foundation.NSSelectorFromString
import platform.Foundation.NSURL
import platform.Foundation.NSURLRequest
import platform.Foundation.NSURLRequestReloadIgnoringLocalCacheData
import platform.Foundation.NSURLResponse
import platform.Foundation.NSURLSession
import platform.Foundation.NSURLSessionDataDelegateProtocol
import platform.Foundation.NSURLSessionDataTask
import platform.Foundation.NSURLSessionResponseAllow
import platform.Foundation.NSURLSessionResponseCancel
import platform.Foundation.NSURLSessionResponseDisposition
import platform.Foundation.NSURLSessionTask
import platform.Foundation.NSURLSessionTaskDelegateProtocol
import platform.Foundation.dataTaskWithRequest
import platform.Foundation.getBytes
import platform.Foundation.setValue
import platform.darwin.NSObject

/**
 * [HttpTransport] on `NSURLSession`. The body is streamed: a slow reader pauses the transfer, so a response of any size
 * (a server that ignores `Range` sends the whole model) needs only a few MiB of memory. Cancelling the coroutine, or
 * returning from the handler before the end of the body, cancels the task.
 *
 * Redirects are followed by the session, but a redirect from HTTPS to plain HTTP fails with
 * [DownloadProtocolException], and request headers other than `Range` are removed when a redirect leaves the original
 * origin (scheme, host, port); on the same origin they are all sent again, `Authorization` included, which
 * `NSURLSession` drops from every redirect by itself. All of this is applied before the redirected request is sent.
 *
 * Each request has a task delegate, which keeps [session]'s own delegate for everything else. Task delegates need iOS
 * 15 / macOS 12: on older systems the request runs in a new session with [session]'s configuration, and a [session]
 * with a delegate of its own, which would be bypassed, fails with [DownloadProtocolException].
 */
@OptIn(ExperimentalForeignApi::class)
public class NSURLSessionHttpTransport(
    private val session: NSURLSession = NSURLSession.sharedSession,
    private val timeoutSeconds: Double = 30.0,
) : HttpTransport {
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
        val body = StreamingDelegate(url, RedirectGuard(headers))
        var ownSession: NSURLSession? = null
        var task = session.dataTaskWithRequest(request)
        if (task.respondsToSelector(NSSelectorFromString("setDelegate:"))) {
            task.delegate = body
        } else {
            if (session.delegate != null) throw DownloadProtocolException("an NSURLSession with a delegate needs iOS 15 or macOS 12")
            val own = NSURLSession.sessionWithConfiguration(session.configuration, body, null)
            ownSession = own
            task = own.dataTaskWithRequest(request)
        }
        try {
            task.resume()
            return handle(StreamedResponse(body.response.await(), body))
        } finally {
            task.cancel() // does nothing once the task has completed
            ownSession?.invalidateAndCancel() // a session holds its delegate until then
        }
    }
}

@OptIn(ExperimentalForeignApi::class)
private class StreamedResponse(private val response: NSHTTPURLResponse, private val body: StreamingDelegate) : HttpResponse {
    private var chunk = ByteArray(0)
    private var offset = 0

    override val statusCode: Int = response.statusCode.toInt()

    override fun header(name: String): String? = response.valueForHTTPHeaderField(name)

    override suspend fun read(buffer: ByteArray): Int {
        while (offset == chunk.size && buffer.isNotEmpty()) {
            chunk = body.next() ?: return -1
            offset = 0
        }
        val n = minOf(buffer.size, chunk.size - offset)
        chunk.copyInto(buffer, 0, offset, offset + n)
        offset += n
        return n
    }
}

private const val MAX_BUFFERED_BYTES = 4L * 1024 * 1024
private const val RESUME_BUFFERED_BYTES = 1L * 1024 * 1024

/**
 * Receives one task's response: [response] first, then the body through [next]. The task is suspended while more than
 * [MAX_BUFFERED_BYTES] wait to be read, and resumed once at most [RESUME_BUFFERED_BYTES] do; what the system had
 * already received still arrives after a suspension. Redirects are decided by [guard]. Delegate calls arrive one after
 * another on the session's delegate queue, reads on the caller's threads.
 */
@OptIn(ExperimentalForeignApi::class)
private class StreamingDelegate(private val url: String, private val guard: RedirectGuard) :
    NSObject(),
    NSURLSessionDataDelegateProtocol {
    val response = CompletableDeferred<NSHTTPURLResponse>()
    private val chunks = Channel<ByteArray>(Channel.UNLIMITED) // bounded by suspending the task

    /** Guards the fields below, so that a suspension and a resumption never overtake each other. */
    private val lock = PlatformLock()
    private var buffered = 0L
    private var suspendedTask: NSURLSessionTask? = null

    /** The next part of the body, or `null` at its end. */
    suspend fun next(): ByteArray? {
        val received = chunks.receiveCatching()
        received.exceptionOrNull()?.let { throw it }
        val bytes = received.getOrNull() ?: return null
        lock.withLock {
            buffered -= bytes.size
            if (buffered <= RESUME_BUFFERED_BYTES) {
                suspendedTask?.resume()
                suspendedTask = null
            }
        }
        return bytes
    }

    override fun URLSession(
        session: NSURLSession,
        task: NSURLSessionTask,
        willPerformHTTPRedirection: NSHTTPURLResponse,
        newRequest: NSURLRequest,
        completionHandler: (NSURLRequest?) -> Unit,
    ): Unit = guard.URLSession(session, task, willPerformHTTPRedirection, newRequest, completionHandler)

    override fun URLSession(
        session: NSURLSession,
        dataTask: NSURLSessionDataTask,
        didReceiveResponse: NSURLResponse,
        completionHandler: (NSURLSessionResponseDisposition) -> Unit,
    ) {
        val refusal = guard.refusal.load()
            ?: didReceiveResponse.URL?.absoluteString?.let { UrlPolicy.redirectError(url, it) }
        val failure = when {
            refusal != null -> DownloadProtocolException(refusal)
            didReceiveResponse !is NSHTTPURLResponse -> DownloadTransportException("no HTTP response from ${UrlPolicy.redact(url)}")
            else -> null
        }
        if (failure == null) {
            val _ = response.complete(didReceiveResponse as NSHTTPURLResponse) // false only for a second response
            completionHandler(NSURLSessionResponseAllow)
        } else {
            fail(failure)
            completionHandler(NSURLSessionResponseCancel)
        }
    }

    override fun URLSession(session: NSURLSession, dataTask: NSURLSessionDataTask, didReceiveData: NSData) {
        val size = didReceiveData.length.toInt() // one part of the body, as received from the network
        if (size == 0) return
        // Copied: the garbage collector does not see how much memory an NSData it keeps alive holds.
        val bytes = ByteArray(size)
        bytes.usePinned { didReceiveData.getBytes(it.addressOf(0), didReceiveData.length) }
        lock.withLock {
            buffered += size
            if (buffered > MAX_BUFFERED_BYTES && suspendedTask == null) {
                suspendedTask = dataTask
                dataTask.suspend()
            }
        }
        val _ = chunks.trySend(bytes) // fails only once the request has failed: nobody reads any more
    }

    override fun URLSession(session: NSURLSession, task: NSURLSessionTask, didCompleteWithError: NSError?) {
        val refusal = guard.refusal.load()
        when {
            refusal != null -> fail(DownloadProtocolException(refusal))
            didCompleteWithError != null -> fail(
                DownloadTransportException(
                    "request to ${UrlPolicy.redact(url)} failed: ${didCompleteWithError.localizedDescription}",
                ),
            )
            else -> {
                // false for both when the response arrived, or the request failed before
                val _ = response.completeExceptionally(
                    DownloadTransportException("no HTTP response from ${UrlPolicy.redact(url)}"),
                )
                val _ = chunks.close()
            }
        }
    }

    /** Fails the request with [error], unless it already ended. */
    private fun fail(error: Exception) {
        val _ = response.completeExceptionally(error) // false when the response arrived: the body fails instead
        val _ = chunks.close(error) // false when the body already ended
    }
}

/**
 * Applies [UrlPolicy] to each redirect before it is sent: refuses an HTTPS -> HTTP downgrade (the task then
 * completes with the redirect response and [refusal] set) and gives the redirected request exactly the caller's
 * headers that may go there. Headers dropped on a change of origin stay dropped on every later redirect, also back to
 * the first origin, as in the JVM transport. One guard serves one task, whose redirects arrive one after another;
 * its calls run on the session's delegate queue.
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
