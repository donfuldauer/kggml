package com.donfuldauer.kggml.models

/**
 * The URL rules of the model downloader (#256): requests use HTTPS unless the app opts in to plain HTTP, a redirect
 * never downgrades HTTPS to HTTP, and caller headers (for example `Authorization`) do not follow a redirect to another
 * origin. Shared by [DownloadRequest] and the platform [HttpTransport]s.
 */
internal object UrlPolicy {
    /** Most redirects a transport follows for one request (the `HttpURLConnection` default). */
    const val MAX_REDIRECTS: Int = 20

    /** HTTP statuses a transport follows as redirects when they carry a `Location`. */
    val REDIRECT_STATUSES: Set<Int> = setOf(301, 302, 303, 307, 308)

    private const val HTTP = "http"
    private const val HTTPS = "https"
    private const val HTTP_PORT = 80
    private const val HTTPS_PORT = 443
    private const val SCHEME_RELATIVE_PREFIX = "//"
    private val SCHEME_PREFIX = Regex("^[A-Za-z][A-Za-z0-9+.-]*://")

    // scheme://[userinfo@]host[:port][/path|?query|#fragment]; host is a bracketed IPv6 literal or a reg-name.
    private val ABSOLUTE_URL =
        Regex("""^([A-Za-z][A-Za-z0-9+.\-]*)://(?:[^@/?#]*@)?(\[[^\]/?#]*]|[^:/?#\[\]@]+)(?::(\d*))?(?:[/?#][\s\S]*)?$""")

    /** The scheme, host and effective port of an `http`/`https` URL. */
    data class Origin(val scheme: String, val host: String, val port: Int?)

    /** The [Origin] of [url], or `null` if it is not an absolute URL with a host. */
    fun originOf(url: String): Origin? {
        val m = ABSOLUTE_URL.matchEntire(url.trim()) ?: return null
        val scheme = m.groupValues[1].lowercase()
        val explicitPort = m.groupValues[3].takeIf { it.isNotEmpty() }?.toIntOrNull()
        val port = explicitPort ?: when (scheme) {
            HTTP -> HTTP_PORT
            HTTPS -> HTTPS_PORT
            else -> null
        }
        return Origin(scheme, m.groupValues[2].lowercase(), port)
    }

    /**
     * Why [url] cannot be downloaded, or `null` when it can: it must be an absolute `https://` URL, or `http://` when
     * [allowInsecureHttp] is set.
     */
    fun requestUrlError(url: String, allowInsecureHttp: Boolean): String? {
        val scheme = originOf(url)?.scheme ?: return "url must be an absolute https:// URL with a host"
        return when {
            scheme == HTTPS -> null
            scheme == HTTP && allowInsecureHttp -> null
            scheme == HTTP ->
                "url must use https: plain http:// is refused unless DownloadRequest.allowInsecureHttp is set " +
                    "(for example for a local test server)"
            else -> "url must use https (unsupported scheme '$scheme')"
        }
    }

    /**
     * Why the redirect from [from] to [to] must not be followed, or `null` when it may: the target must be an
     * absolute `http`/`https` URL, and a redirect from `https` must stay on `https`.
     */
    fun redirectError(from: String, to: String): String? {
        val target = originOf(to)
        val targetScheme = target?.scheme
        return when {
            targetScheme != HTTP && targetScheme != HTTPS ->
                "refused redirect from ${redact(from)} to unsupported URL ${redact(to)}"
            targetScheme == HTTP && originOf(from)?.scheme != HTTP ->
                "refused redirect from HTTPS to plain HTTP (${redact(from)} -> ${redact(to)})"
            else -> null
        }
    }

    /**
     * [url] without its userinfo, query and fragment, for error messages: a password or a presigned redirect's query
     * (for example `X-Amz-Signature`) is a credential.
     */
    fun redact(url: String): String {
        val withoutQuery = url.substringBefore('#').substringBefore('?')
        // A scheme-relative reference ("//host/path") starts with its authority; an absolute URL's follows its
        // "scheme://". A "://" anywhere else (in a path) starts no authority.
        val authorityStart = SCHEME_RELATIVE_PREFIX.length.takeIf { withoutQuery.startsWith(SCHEME_RELATIVE_PREFIX) }
            ?: SCHEME_PREFIX.find(withoutQuery)?.range?.last?.plus(1)
            ?: return withoutQuery
        val authorityEnd = withoutQuery.indexOf('/', authorityStart).takeIf { it >= 0 } ?: withoutQuery.length
        val at = withoutQuery.lastIndexOf('@', authorityEnd - 1)
        return if (at >= authorityStart) withoutQuery.removeRange(authorityStart, at + 1) else withoutQuery
    }

    /**
     * The request headers to send to [to] after a redirect from [from]: all of [headers] on the same origin
     * (scheme, host, port), otherwise only the downloader's `Range`, so credentials never reach another origin.
     */
    fun headersForRedirect(headers: Map<String, String>, from: String, to: String): Map<String, String> {
        val fromOrigin = originOf(from)
        if (fromOrigin != null && fromOrigin == originOf(to)) return headers
        return headers.filterKeys { it.equals("Range", ignoreCase = true) }
    }
}
