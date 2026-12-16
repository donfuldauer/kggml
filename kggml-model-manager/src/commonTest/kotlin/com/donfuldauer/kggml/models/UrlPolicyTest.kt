package com.donfuldauer.kggml.models

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** [UrlPolicy] and the HTTPS-only default of [DownloadRequest] (#256). */
class UrlPolicyTest {
    @Test
    fun originsAreParsed() {
        assertEquals(UrlPolicy.Origin("https", "h.example", 443), UrlPolicy.originOf("HTTPS://H.Example/a?b#c"))
        assertEquals(UrlPolicy.Origin("http", "h", 80), UrlPolicy.originOf("http://h"))
        assertEquals(UrlPolicy.Origin("http", "h", 8080), UrlPolicy.originOf("http://user:pw@h:8080/x"))
        assertEquals(UrlPolicy.Origin("https", "[::1]", 8443), UrlPolicy.originOf("https://[::1]:8443/m"))
        assertEquals(UrlPolicy.Origin("ftp", "h", null), UrlPolicy.originOf("ftp://h/m"))
        listOf("", "h/m", "/m", "https:/h/m", "https://", "https:///m", "https://h:x/m").forEach {
            assertNull(UrlPolicy.originOf(it), it)
        }
    }

    @Test
    fun requestsNeedHttpsUnlessPlainHttpIsAllowed() {
        assertNull(UrlPolicy.requestUrlError("https://h/m", allowInsecureHttp = false))
        assertNull(UrlPolicy.requestUrlError("HTTPS://h/m", allowInsecureHttp = false))
        assertNotNull(UrlPolicy.requestUrlError("http://h/m", allowInsecureHttp = false))
        assertNull(UrlPolicy.requestUrlError("http://h/m", allowInsecureHttp = true))
        // Other schemes and relative URLs are refused even with the opt-in.
        listOf("ftp://h/m", "file:///m", "h/m", "//h/m").forEach {
            assertNotNull(UrlPolicy.requestUrlError(it, allowInsecureHttp = true), it)
        }
    }

    @Test
    fun downloadRequestRejectsPlainHttpByDefault() {
        val e = assertFailsWith<IllegalArgumentException> { DownloadRequest("http://h/m", "/d/m") }
        assertTrue(e.message!!.contains("allowInsecureHttp"), e.message)
        assertFailsWith<IllegalArgumentException> { DownloadRequest("ftp://h/m", "/d/m", allowInsecureHttp = true) }
        assertFailsWith<IllegalArgumentException> { DownloadRequest("models/m.gguf", "/d/m") }
        val insecure = DownloadRequest("http://localhost:8080/m", "/d/m", allowInsecureHttp = true)
        assertTrue(insecure.allowInsecureHttp)
        assertFalse(DownloadRequest("https://h/m", "/d/m").allowInsecureHttp)
        // copy() validates too.
        assertFailsWith<IllegalArgumentException> { insecure.copy(allowInsecureHttp = false) }
    }

    @Test
    fun redactedUrlsKeepNoUserinfoQueryOrFragment() {
        assertEquals("https://h.example/a/b", UrlPolicy.redact("https://u:pw@h.example/a/b?X-Amz-Signature=s#f"))
        assertEquals("http://h:8080", UrlPolicy.redact("http://u@h:8080?q"))
        assertEquals("https://h/a@b", UrlPolicy.redact("https://h/a@b"), "an @ in the path is not userinfo")
        assertEquals("models/a.gguf", UrlPolicy.redact("models/a.gguf?x"))
        assertEquals("//h.example/bad path", UrlPolicy.redact("//u:pw@h.example/bad path?sig=s"), "scheme-relative")
        assertEquals("//h/a@b", UrlPolicy.redact("//h/a@b"), "an @ in a scheme-relative path is not userinfo")
        assertEquals("//h/p://o", UrlPolicy.redact("//u:pw@h/p://o?sig=s"), "a :// in a scheme-relative path")
        assertEquals("https://h/p://o@x", UrlPolicy.redact("https://u:pw@h/p://o@x"), "a :// and an @ in the path")
        assertEquals("a/b://c@d", UrlPolicy.redact("a/b://c@d"), "a relative path with :// has no authority")
        assertEquals(
            "refused redirect from HTTPS to plain HTTP (https://a/m -> http://a/p)",
            UrlPolicy.redirectError("https://a/m?sig=1", "http://u:pw@a/p?X-Amz-Signature=s"),
        )
    }

    @Test
    fun redirectsNeverDowngradeHttps() {
        assertNull(UrlPolicy.redirectError("https://a/m", "https://b/m"))
        assertNull(UrlPolicy.redirectError("http://a/m", "https://b/m"))
        assertNull(UrlPolicy.redirectError("http://a/m", "http://b/m"))
        assertEquals(
            "refused redirect from HTTPS to plain HTTP (https://a/m -> http://a/m)",
            UrlPolicy.redirectError("https://a/m", "http://a/m"),
        )
        assertNotNull(UrlPolicy.redirectError("https://a/m", "HTTP://a/m"))
        assertNotNull(UrlPolicy.redirectError("https://a/m", "ftp://a/m"))
        assertNotNull(UrlPolicy.redirectError("http://a/m", "file:///etc/passwd"))
        assertNotNull(UrlPolicy.redirectError("", "http://a/m"), "an unknown source fails closed")
    }

    @Test
    fun credentialsDoNotCrossOrigins() {
        val headers = mapOf("Authorization" to "Bearer t", "range" to "bytes=0-9")
        assertEquals(headers, UrlPolicy.headersForRedirect(headers, "https://h/a", "https://H:443/b?x"))
        val rangeOnly = mapOf("range" to "bytes=0-9")
        assertEquals(rangeOnly, UrlPolicy.headersForRedirect(headers, "https://h/a", "https://cdn.h/a"))
        assertEquals(rangeOnly, UrlPolicy.headersForRedirect(headers, "https://h/a", "https://h:8443/a"))
        assertEquals(rangeOnly, UrlPolicy.headersForRedirect(headers, "http://h/a", "https://h/a"))
        assertEquals(rangeOnly, UrlPolicy.headersForRedirect(headers, "", "https://h/a"))
    }
}
