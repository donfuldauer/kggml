package com.donfuldauer.kggml.models

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlinx.cinterop.ExperimentalForeignApi
import platform.Foundation.NSHTTPURLResponse
import platform.Foundation.NSMutableURLRequest
import platform.Foundation.NSURL
import platform.Foundation.NSURLRequest
import platform.Foundation.NSURLSession
import platform.Foundation.setValue
import platform.Foundation.valueForHTTPHeaderField

/** The headers and refusals of [RedirectGuard], called the way `NSURLSession` calls it for each redirect. */
@OptIn(ExperimentalForeignApi::class)
class RedirectGuardTest {
    private val headers = mapOf(
        "Authorization" to "Bearer dummy",
        "Cookie" to "id=dummy",
        "X-Api-Key" to "dummy",
        "Range" to "bytes=0-15",
    )
    private val rangeOnly = headers.filterKeys { it == "Range" }

    /** The request [guard] sends for a redirect; [proposed] are the headers of the system's own proposal for it. */
    private fun redirect(guard: RedirectGuard, from: String, to: String, proposed: Map<String, String>): NSURLRequest? {
        val request = NSMutableURLRequest(uRL = url(to))
        proposed.forEach { (name, value) -> request.setValue(value, forHTTPHeaderField = name) }
        val response = NSHTTPURLResponse(uRL = url(from), statusCode = 307, HTTPVersion = "HTTP/1.1", headerFields = null)
        val session = NSURLSession.sharedSession
        var calls = 0
        var sent: NSURLRequest? = null
        guard.URLSession(session, session.dataTaskWithRequest(request), response, request) {
            calls++
            sent = it
        }
        assertEquals(1, calls, "completion handler calls")
        return sent
    }

    private fun url(value: String): NSURL = assertNotNull(NSURL.URLWithString(value))

    private fun NSURLRequest?.callerHeaders(): Map<String, String> {
        val request = assertNotNull(this)
        return headers.keys.mapNotNull { name -> request.valueForHTTPHeaderField(name)?.let { name to it } }.toMap()
    }

    @Test
    fun sameOriginRedirectRestoresTheAuthorizationTheSystemDropped() {
        val sent = redirect(RedirectGuard(headers), "https://a.test/1", "https://a.test/2", headers - "Authorization")
        assertEquals(headers, sent.callerHeaders())
    }

    @Test
    fun crossOriginRedirectKeepsOnlyRange() {
        val sent = redirect(RedirectGuard(headers), "https://a.test/1", "https://b.test/1", headers)
        assertEquals(rangeOnly, sent.callerHeaders())
    }

    @Test
    fun droppedHeadersStayDroppedOnLaterRedirects() {
        val guard = RedirectGuard(headers)
        val hops = listOf("https://a.test/1", "https://b.test/1", "https://b.test/2", "https://a.test/2", "https://a.test/3")
        for ((from, to) in hops.zipWithNext()) {
            // Even if the system proposed every header again.
            assertEquals(rangeOnly, redirect(guard, from, to, headers).callerHeaders(), "$from -> $to")
        }
    }

    @Test
    fun httpsToHttpIsRefused() {
        val guard = RedirectGuard(headers)
        assertNull(redirect(guard, "https://a.test/1", "http://a.test/2", headers))
        assertNotNull(guard.refusal.load())
    }
}
