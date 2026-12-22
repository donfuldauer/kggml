package com.donfuldauer.kggml.models

/*
 * Reading the Hugging Face Hub API answers for HuggingFaceResolver (#294): the revision and tree JSON, the error
 * mapping, the capped body reader, the next-page link, and the URL percent-encoding.
 */

internal val COMMIT_SHA = Regex("^[0-9a-f]{40}$")
internal val GIT_SHA1 = Regex("^[0-9a-fA-F]{40}$")
internal val SHA256_LOWER = Regex("^[0-9a-f]{64}$")
private val SHA256_ANY_CASE = Regex("^[0-9a-fA-F]{64}$")

/** Most bytes of one Hub API response body. */
internal const val MAX_HUB_BODY_BYTES: Int = 8 * 1024 * 1024
private const val INITIAL_BODY_BUFFER = 4 * 1024
private val IDENTITY_ENCODINGS = setOf(null, "", "identity")
private const val READ_CHUNK = 16 * 1024
private const val HTTP_UNAUTHORIZED = 401
private const val HTTP_FORBIDDEN = 403
private const val HTTP_NOT_FOUND = 404
private const val HTTP_TIMEOUT = 408
private const val HTTP_TOO_MANY = 429
private val HTTP_SERVER_ERRORS = 500..599

/** Whether [value] contains an ASCII control character. */
internal fun hasControl(value: String): Boolean = value.any { it < ' ' || it == '\u007f' }

/** Throws a [HuggingFaceResponseException] with [message]. */
internal fun hubResponseError(message: String): Nothing = throw HuggingFaceResponseException(message)

/** The commit a revision points to, and whether its repository is gated. */
internal class HubRevision(val commitSha: String, val gated: Boolean)

/** Reads the `/revision/` answer: `sha` (40 lowercase hex) and `gated` (`false`, `true`, `"auto"`, `"manual"`). */
internal fun hubRevision(file: HuggingFaceFile, body: Any?): HubRevision {
    val json = body as? Map<*, *> ?: hubResponseError("$file: revision response is not a JSON object")
    val commitSha = (json["sha"] as? String)?.takeIf { COMMIT_SHA.matches(it) }
        ?: hubResponseError("$file: revision response has no valid 'sha'")
    val gated = when (val g = json["gated"]) {
        null, false -> false
        true -> true
        is String -> g != "false"
        else -> hubResponseError("$file: revision response has an invalid 'gated'")
    }
    return HubRevision(commitSha, gated)
}

/** The resolution of [file] from its `/tree/` [entry] (a `"type":"file"` object). */
internal fun hubEntry(file: HuggingFaceFile, endpoint: String, revision: HubRevision, entry: Map<*, *>): ResolvedHuggingFaceFile {
    val size = (entry["size"] as? Long)?.takeIf { it >= 0 } ?: hubResponseError("$file: tree entry has no valid 'size'")
    val oid = (entry["oid"] as? String)?.takeIf { GIT_SHA1.matches(it) } ?: hubResponseError("$file: tree entry has no valid 'oid'")
    return ResolvedHuggingFaceFile(
        file = file,
        commitSha = revision.commitSha,
        sizeBytes = size,
        sha256 = lfsSha256(file, revision.gated, size, entry["lfs"]),
        gitBlobSha1 = oid.lowercase(),
        downloadUrl = hubDownloadUrl(endpoint, file, revision.commitSha),
    )
}

/**
 * The lowercase SHA-256 of an entry's `lfs` object, or `null` when the file is not in LFS. A masked digest (the Hub
 * shows `*`s without access to a gated repository) is a [HuggingFaceAccessException].
 */
private fun lfsSha256(file: HuggingFaceFile, gated: Boolean, size: Long, lfs: Any?): String? {
    if (lfs == null) return null
    val json = lfs as? Map<*, *> ?: hubResponseError("$file: tree entry has an invalid 'lfs'")
    val oid = json["oid"] as? String ?: hubResponseError("$file: tree entry has no 'lfs.oid'")
    if (!SHA256_ANY_CASE.matches(oid)) {
        if (gated) throw HuggingFaceAccessException(file, HTTP_FORBIDDEN, gated = true)
        hubResponseError("$file: tree entry has an invalid 'lfs.oid'")
    }
    if (json["size"] != size) hubResponseError("$file: 'lfs.size' differs from 'size'")
    return oid.lowercase()
}

/** `"<endpoint>/<repo>/resolve/<commitSha>/<percent-encoded path>"`. */
internal fun hubDownloadUrl(endpoint: String, file: HuggingFaceFile, commitSha: String): String =
    "$endpoint/${file.repo}/resolve/$commitSha/${HubUrls.encodePath(file.path)}"

/**
 * The exception for a non-200 Hub answer of [status] with `X-Error-Code` [errorCode] to [url] (without its query).
 * Retryable statuses (408, 429, 5xx) become [DownloadTransportException].
 */
internal fun hubError(file: HuggingFaceFile, status: Int, errorCode: String?, hasToken: Boolean, url: String): Exception {
    val gatedRepo = errorCode.equals("GatedRepo", ignoreCase = true)
    val denied = status == HTTP_UNAUTHORIZED || status == HTTP_FORBIDDEN
    return when {
        status == HTTP_TIMEOUT || status == HTTP_TOO_MANY || status in HTTP_SERVER_ERRORS ->
            DownloadTransportException("HTTP $status for $url")
        status == HTTP_NOT_FOUND -> HuggingFaceNotFoundException(file, notFoundKind(errorCode))
        denied && gatedRepo -> HuggingFaceAccessException(file, status, gated = true)
        status == HTTP_UNAUTHORIZED && !hasToken -> HuggingFaceNotFoundException(file, HuggingFaceNotFoundException.Kind.REPOSITORY)
        denied -> HuggingFaceAccessException(file, status, gated = false)
        else -> DownloadHttpException(status, url)
    }
}

private fun notFoundKind(errorCode: String?): HuggingFaceNotFoundException.Kind = when {
    errorCode.equals("RevisionNotFound", ignoreCase = true) -> HuggingFaceNotFoundException.Kind.REVISION
    errorCode.equals("EntryNotFound", ignoreCase = true) -> HuggingFaceNotFoundException.Kind.FILE
    else -> HuggingFaceNotFoundException.Kind.REPOSITORY
}

/**
 * Reads the whole body of [response], failing beyond [MAX_HUB_BODY_BYTES]. A body shorter than its `Content-Length`
 * was cut off by the connection: that is a (retried) [DownloadTransportException].
 */
internal suspend fun readHubBody(response: HttpResponse, file: HuggingFaceFile): ByteArray {
    var bytes = ByteArray(INITIAL_BODY_BUFFER)
    var size = 0
    val chunk = ByteArray(READ_CHUNK)
    while (true) {
        val n = response.read(chunk)
        if (n < 0) break
        if (size + n > MAX_HUB_BODY_BYTES) hubResponseError("$file: Hub response larger than $MAX_HUB_BODY_BYTES bytes")
        if (size + n > bytes.size) bytes = bytes.copyOf(maxOf(size + n, minOf(bytes.size * 2, MAX_HUB_BODY_BYTES)))
        chunk.copyInto(bytes, size, 0, n)
        size += n
    }
    // The length counts encoded bytes, so it says nothing about a body the transport decoded.
    val encoding = response.header("Content-Encoding")?.trim()?.lowercase()
    val declared = response.header("Content-Length")?.trim()?.toLongOrNull()?.takeIf { encoding in IDENTITY_ENCODINGS }
    if (declared != null && size < declared) {
        throw DownloadTransportException("$file: Hub response ended after $size of $declared bytes")
    }
    return bytes.copyOf(size)
}

/**
 * The `rel="next"` target of a `Link` [header], resolved against [endpoint], or `null` on the last page. A target on
 * another origin than [origin] is a [HuggingFaceResponseException], so the token never leaves the endpoint.
 */
internal fun nextPageUrl(header: String?, endpoint: String, origin: UrlPolicy.Origin, file: HuggingFaceFile): String? {
    val target = header?.let { linkTarget(it, "next") } ?: return null
    val absolute = if (target.startsWith("/") && !target.startsWith("//")) endpoint + target else target
    if (UrlPolicy.originOf(absolute) != origin) hubResponseError("$file: the tree listing's next page is on another origin")
    return absolute
}

/**
 * The target of the first link in a `Link` [header] (RFC 8288) whose `rel` parameter lists [relation] (relation types
 * compare case-insensitively), or `null`.
 */
internal fun linkTarget(header: String, relation: String): String? = LinkHeaderParser(header).links()
    .firstOrNull { (_, relations) -> relations.any { it.equals(relation, ignoreCase = true) } }
    ?.first

/** A reader of the links of a `Link` header (RFC 8288 section 3): `<target>; param=value; param="quoted", <target>…`. */
private class LinkHeaderParser(private val text: String) {
    private var pos = 0

    /** Each link's target and relation types, up to the first malformed link. */
    fun links(): List<Pair<String, List<String>>> {
        val links = ArrayList<Pair<String, List<String>>>()
        while (next { it.isWhitespace() || it == ',' } == '<') {
            val end = text.indexOf('>', pos)
            if (end < 0) break
            val target = text.substring(pos + 1, end)
            pos = end + 1
            links += target to relations()
        }
        return links
    }

    /**
     * The relation types of the current link: those of its first `rel` parameter (later ones are ignored). A link with
     * an `anchor` parameter relates another context than the response's, which is not supported: RFC 8288 section 3.2
     * then has the whole link ignored, so it has none.
     */
    private fun relations(): List<String> {
        var relations: List<String>? = null
        var anchored = false
        while (next { it.isWhitespace() } == ';') {
            pos++
            skipWhile { it.isWhitespace() }
            val name = token()
            val value = if (next { it.isWhitespace() } == '=') {
                pos++
                if (next { it.isWhitespace() } == '"') quoted() else token()
            } else {
                ""
            }
            if (relations == null && name.equals("rel", ignoreCase = true)) {
                relations = value.split(' ', '\t').filter { it.isNotEmpty() }
            }
            if (name.equals("anchor", ignoreCase = true)) anchored = true
        }
        return if (anchored) emptyList() else relations.orEmpty()
    }

    /** Skips characters matching [predicate]. */
    private inline fun skipWhile(predicate: (Char) -> Boolean) {
        while (pos < text.length && predicate(text[pos])) pos++
    }

    /** Skips characters matching [skipped]; returns the character after them, or `null` at the end. */
    private inline fun next(skipped: (Char) -> Boolean): Char? {
        skipWhile(skipped)
        return text.getOrNull(pos)
    }

    /** A token: everything up to whitespace or a `;`, `,` or `=`. */
    private fun token(): String {
        val start = pos
        skipWhile { !it.isWhitespace() && it != ';' && it != ',' && it != '=' }
        return text.substring(start, pos)
    }

    /** A quoted string starting at the opening `"`, without its quotes and backslash escapes. */
    private fun quoted(): String = buildString {
        pos++
        while (pos < text.length && text[pos] != '"') {
            if (text[pos] == '\\' && pos + 1 < text.length) pos++
            append(text[pos++])
        }
        pos++ // the closing quote (past the end when it is missing)
    }
}

/** Percent-encoding of Hub URL parts (RFC 3986: every byte except the unreserved characters is encoded). */
internal object HubUrls {
    private const val HEX = "0123456789ABCDEF"
    private const val HEX_RADIX = 16
    private const val NIBBLE = 4
    private const val LOW_NIBBLE = 0xF
    private const val BYTE_MASK = 0xFF
    private const val ESCAPE_LENGTH = 3
    private val UNRESERVED: Set<Char> = (('A'..'Z') + ('a'..'z') + ('0'..'9') + "-._~".toList()).toSet()

    /** [value] with every byte but `A-Z a-z 0-9 - . _ ~` percent-encoded (so `/` becomes `%2F`). */
    fun encodeSegment(value: String): String = buildString {
        for (b in value.encodeToByteArray()) {
            val v = b.toInt() and BYTE_MASK
            if (v.toChar() in UNRESERVED) append(v.toChar()) else append('%').append(HEX[v shr NIBBLE]).append(HEX[v and LOW_NIBBLE])
        }
    }

    /** [path] with each `/`-separated segment encoded by [encodeSegment]. */
    fun encodePath(path: String): String = path.split('/').joinToString("/") { encodeSegment(it) }

    /**
     * Decodes the `%XX` sequences of [value] as UTF-8.
     *
     * @throws IllegalArgumentException on a malformed escape or invalid UTF-8.
     */
    fun decode(value: String): String {
        if ('%' !in value) return value
        val bytes = ArrayList<Byte>(value.length)
        var i = 0
        while (i < value.length) {
            if (value[i] == '%') {
                require(i + 2 < value.length) { "malformed percent-escape in '$value'" }
                val hi = value[i + 1].digitToIntOrNull(HEX_RADIX)
                val lo = value[i + 2].digitToIntOrNull(HEX_RADIX)
                require(hi != null && lo != null) { "malformed percent-escape in '$value'" }
                bytes += (hi * HEX_RADIX + lo).toByte()
                i += ESCAPE_LENGTH
            } else {
                val end = value.indexOf('%', i).let { if (it < 0) value.length else it }
                value.substring(i, end).encodeToByteArray().forEach { bytes += it }
                i = end
            }
        }
        return try {
            bytes.toByteArray().decodeToString(throwOnInvalidSequence = true)
        } catch (e: CharacterCodingException) {
            throw IllegalArgumentException("percent-escapes in '$value' are not UTF-8", e)
        }
    }
}
