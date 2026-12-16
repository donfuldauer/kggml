package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext

/**
 * A file in a Hugging Face Hub **model** repository (datasets and Spaces are not supported).
 *
 * Resolve it with [HuggingFaceResolver] to pin it to a commit and read its size and SHA-256, then download it with
 * [ModelDownloader].
 *
 * @property repo `"owner/name"` of a model repository.
 * @property path path inside the repository, `/`-separated, for example `"ggml-tiny.en.bin"` or `"q4/model.gguf"`.
 * @property revision branch, tag or 40-hex commit SHA; branch names with `/` (`refs/pr/1`) are allowed.
 * @throws IllegalArgumentException if [repo], [path] or [revision] is malformed (for example a `..` path segment).
 */
@ExperimentalKggmlApi
public data class HuggingFaceFile(
    val repo: String,
    val path: String,
    val revision: String = DEFAULT_REVISION,
) {
    init {
        val parts = repo.split('/')
        require(parts.size == 2 && parts.all { REPO_PART.matches(it) && ".." !in it }) {
            "repo must be 'owner/name' (letters, digits, '.', '_', '-'): '$repo'"
        }
        val segments = path.split('/')
        require(
            path.isNotBlank() && !path.startsWith("/") && '\\' !in path && !hasControl(path) &&
                segments.none { it.isEmpty() || it == "." || it == ".." },
        ) { "path must be a relative '/'-separated file path without empty, '.' or '..' segments: '$path'" }
        require(revision.isNotBlank() && !hasControl(revision) && revision.split('/').none { it == ".." }) {
            "revision must be a branch, tag or commit SHA: '$revision'"
        }
    }

    /** The last path segment: the default cache file name. */
    val fileName: String get() = path.substringAfterLast('/')

    /** `true` when [revision] is a full commit SHA: immutable, so its resolution can be reused offline forever. */
    val isPinned: Boolean get() = COMMIT_SHA.matches(revision)

    /** `"hf://<repo>@<percent-encoded revision>/<path>"`, which [parse] reads back. */
    override fun toString(): String = "hf://$repo@${HubUrls.encodeSegment(revision)}/$path"

    /** Defaults and the reference parser of [HuggingFaceFile]. */
    public companion object {
        /** The revision used when none is given. */
        public const val DEFAULT_REVISION: String = "main"

        private val REPO_PART = Regex("^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?$")
        private val WEB_HOSTS = setOf("huggingface.co", "hf.co")
        private val URL_KINDS = setOf("resolve", "blob")
        private const val HF_PARTS = 3
        private const val URL_PATH_START = 5

        /**
         * Parses a Hub file reference:
         * - `hf://owner/name/path` (revision `main`);
         * - `hf://owner/name@rev/path` (the `huggingface_hub` `HfFileSystem` syntax; a `/` in `rev` is
         *   percent-encoded, for example `refs%2Fpr%2F1`);
         * - `https://huggingface.co/owner/name/resolve/rev/path` and `.../blob/rev/path` URLs (`rev` is the single
         *   segment after `resolve` / `blob`; segments are percent-decoded; a query or fragment is ignored).
         *
         * @throws IllegalArgumentException for any other form.
         */
        public fun parse(reference: String): HuggingFaceFile {
            val ref = reference.trim()
            return when {
                ref.startsWith("hf://") -> parseHf(ref.removePrefix("hf://"))
                ref.startsWith("https://", ignoreCase = true) -> parseUrl(ref.substring("https://".length))
                else -> throw IllegalArgumentException(
                    "not a Hugging Face reference (hf://... or https://huggingface.co/...): '$reference'",
                )
            }
        }

        private fun parseHf(rest: String): HuggingFaceFile {
            val parts = rest.split('/', limit = HF_PARTS)
            require(parts.size == HF_PARTS) { "expected hf://owner/name[@revision]/path: 'hf://$rest'" }
            val (owner, nameAndRev, path) = parts
            val at = nameAndRev.indexOf('@')
            val name = if (at < 0) nameAndRev else nameAndRev.substring(0, at)
            val revision = if (at < 0) DEFAULT_REVISION else HubUrls.decode(nameAndRev.substring(at + 1))
            return HuggingFaceFile("$owner/$name", path, revision)
        }

        private fun parseUrl(rest: String): HuggingFaceFile {
            val withoutQuery = rest.substringBefore('#').substringBefore('?')
            val segments = withoutQuery.split('/')
            require(segments.size > URL_PATH_START) { "expected https://huggingface.co/owner/name/resolve/revision/path: 'https://$rest'" }
            val (host, owner, name, kind, revision) = segments
            require(host.lowercase() in WEB_HOSTS && kind in URL_KINDS) {
                "expected https://huggingface.co/owner/name/(resolve|blob)/revision/path: 'https://$rest'"
            }
            val path = segments.drop(URL_PATH_START).joinToString("/") { HubUrls.decode(it) }
            return HuggingFaceFile("$owner/$name", path, HubUrls.decode(revision))
        }
    }
}

/**
 * A [HuggingFaceFile] pinned to a commit, with the size and digest the Hub reports for it.
 *
 * @property file the reference that was resolved.
 * @property commitSha the 40-hex lowercase commit the requested revision pointed to.
 * @property sizeBytes the file size in bytes.
 * @property sha256 lowercase hex SHA-256 of the LFS object, or `null` for a file stored in git (not LFS): such a file
 *   is downloaded size-checked and commit-pinned, but not hash-verified.
 * @property gitBlobSha1 the git blob SHA-1 of the entry (`oid`; for an LFS file, the blob of its pointer).
 * @property downloadUrl `"<endpoint>/<repo>/resolve/<commitSha>/<percent-encoded path>"`: pinned to the commit, so the
 *   bytes cannot change between resolution and download.
 * @property fromCache `true` when this came from the cache sidecar instead of the Hub
 *   ([HuggingFaceResolver.resolve] with a [ModelCache]).
 */
@ExperimentalKggmlApi
public data class ResolvedHuggingFaceFile(
    val file: HuggingFaceFile,
    val commitSha: String,
    val sizeBytes: Long,
    val sha256: String?,
    val gitBlobSha1: String,
    val downloadUrl: String,
    val fromCache: Boolean = false,
) {
    init {
        require(COMMIT_SHA.matches(commitSha)) { "commitSha must be 40 lowercase hex digits" }
        require(sizeBytes >= 0) { "sizeBytes must be >= 0" }
        require(sha256 == null || SHA256_LOWER.matches(sha256)) { "sha256 must be 64 lowercase hex digits" }
        require(GIT_SHA1.matches(gitBlobSha1)) { "gitBlobSha1 must be 40 hex digits" }
    }
}

/**
 * Resolves [HuggingFaceFile] references on the Hugging Face Hub (or a mirror at [endpoint]) to commit-pinned,
 * verifiable [DownloadRequest]s.
 *
 * [resolve] makes two GET requests: the revision (`/api/models/<repo>/revision/<rev>`) for its commit SHA, then the
 * directory listing at that commit (`/api/models/<repo>/tree/<commit>[/<dir>]`, following up to 100 pages) for the file's
 * size and LFS SHA-256. Requests go only to [endpoint]'s origin, with `Authorization: Bearer <token>` when a token is
 * set. Network errors and HTTP 408 / 429 / 5xx are retried [maxRetries] times with exponential backoff from
 * [initialRetryDelay], then surface as [DownloadTransportException]; other answers map to the [HuggingFaceException]
 * subclasses or [DownloadHttpException].
 *
 * @param transport the HTTP client.
 * @param endpoint `https://host[:port]` of the Hub or a mirror, without a path; a trailing `/` is trimmed.
 * @param token a Hugging Face user access token for gated or private repositories. It is sent only to [endpoint]'s
 *   origin (never to the CDN a download redirects to), and never appears in [toString] or in exception messages.
 * @param maxRetries retries of a request after a network error or HTTP 408 / 429 / 5xx.
 * @param initialRetryDelay delay before the first retry; doubled for each following one.
 * @param ioDispatcher dispatcher of the blocking HTTP and cache I/O.
 * @throws IllegalArgumentException if [endpoint] or [token] is malformed, or a limit is out of range.
 */
@ExperimentalKggmlApi
public class HuggingFaceResolver(
    private val transport: HttpTransport = defaultHttpTransport(),
    endpoint: String = DEFAULT_ENDPOINT,
    private val token: String? = null,
    private val maxRetries: Int = 3,
    private val initialRetryDelay: Duration = 500.milliseconds,
    private val ioDispatcher: CoroutineDispatcher = modelIoDispatcher(),
) {
    /** `https://host[:port]` of the Hub (or mirror) this resolver talks to, without a trailing `/`. */
    public val endpoint: String = endpoint.trimEnd('/')

    private val origin: UrlPolicy.Origin

    init {
        require(ENDPOINT.matches(this.endpoint)) { "endpoint must be https://host[:port] without a path: '$endpoint'" }
        origin = requireNotNull(UrlPolicy.originOf(this.endpoint)) { "endpoint must be https://host[:port]" }
        require(token == null || (token.isNotBlank() && token == token.trim() && !hasControl(token))) {
            "token must be non-blank, without surrounding whitespace or control characters"
        }
        require(maxRetries >= 0) { "maxRetries must be >= 0" }
    }

    /**
     * Resolves [file] on the Hub: its commit SHA, size, SHA-256 and commit-pinned download URL.
     *
     * @throws HuggingFaceNotFoundException if the repository, revision or file does not exist.
     * @throws HuggingFaceAccessException if access is denied (gated repository, rejected token).
     * @throws HuggingFaceResponseException if the Hub's answer is malformed.
     * @throws DownloadTransportException if the Hub is unreachable (after the retries).
     * @throws DownloadHttpException for another HTTP error status.
     */
    public suspend fun resolve(file: HuggingFaceFile): ResolvedHuggingFaceFile = withContext(ioDispatcher) {
        resolveOnline(file)
    }

    /**
     * Resolves [file] like [resolve], keeping the result as a sidecar file next to [fileName] in [cache]
     * (`<fileName>` + [ModelCache.METADATA_SUFFIX]) for offline use:
     * - a pinned reference ([HuggingFaceFile.isPinned]) with a matching sidecar is answered from it without any
     *   request (a commit never changes);
     * - otherwise the Hub is asked and the sidecar written (or replaced) on success;
     * - when the Hub is unreachable ([DownloadTransportException], including HTTP 5xx / 429 after the retries) and a
     *   matching sidecar exists, the sidecar is returned. For a branch or tag it may be stale: the branch may have
     *   moved since. The other errors are answers, not outages, and never fall back.
     *
     * Results from the sidecar have [ResolvedHuggingFaceFile.fromCache] set. A corrupt sidecar, or one written for
     * another endpoint, repository, path or revision (or, for a pinned reference, naming another commit), is ignored.
     *
     * @throws IllegalArgumentException if [fileName] is not a valid cache file name.
     * @throws ModelFileSystemException if the sidecar cannot be written.
     */
    public suspend fun resolve(
        file: HuggingFaceFile,
        cache: ModelCache,
        fileName: String = file.fileName,
    ): ResolvedHuggingFaceFile = withContext(ioDispatcher) {
        val _ = cache.pathFor(fileName) // validates the name
        val cached = cache.readMetadata(fileName)?.let { sidecarResolution(endpoint, file, it) }
        if (cached != null && file.isPinned) return@withContext cached
        val resolved = try {
            resolveOnline(file)
        } catch (e: DownloadTransportException) {
            return@withContext cached ?: throw e
        }
        cache.writeMetadata(fileName, sidecarJson(endpoint, resolved, currentTimeMillis()))
        resolved
    }

    /**
     * A [DownloadRequest] of [resolved] to [destination]: its commit-pinned URL, size and SHA-256 (none for a non-LFS
     * file), and `Authorization: Bearer <token>` when a token is set and the URL is on [endpoint]'s origin.
     */
    public fun downloadRequest(resolved: ResolvedHuggingFaceFile, destination: String): DownloadRequest = DownloadRequest(
        url = resolved.downloadUrl,
        destination = destination,
        expectedSha256 = resolved.sha256,
        expectedSizeBytes = resolved.sizeBytes,
        headers = if (UrlPolicy.originOf(resolved.downloadUrl) == origin) authHeaders() else emptyMap(),
    )

    /** [downloadRequest] to [fileName] in [cache]. */
    public fun downloadRequest(
        resolved: ResolvedHuggingFaceFile,
        cache: ModelCache,
        fileName: String = resolved.file.fileName,
    ): DownloadRequest = downloadRequest(resolved, cache.pathFor(fileName))

    /** The endpoint, and `token=<redacted>` when a token is set; never the token itself. */
    override fun toString(): String =
        "HuggingFaceResolver(endpoint=$endpoint${if (token != null) ", token=<redacted>" else ""})"

    private fun authHeaders(): Map<String, String> = token?.let { mapOf("Authorization" to "Bearer $it") }.orEmpty()

    private suspend fun resolveOnline(file: HuggingFaceFile): ResolvedHuggingFaceFile {
        val repoUrl = "$endpoint/api/models/${file.repo}"
        val revision = hubRevision(file, fetch("$repoUrl/revision/${HubUrls.encodeSegment(file.revision)}$EXPAND", file).body)
        val dir = file.path.substringBeforeLast('/', missingDelimiterValue = "")
        var url: String? = "$repoUrl/tree/${revision.commitSha}" + if (dir.isEmpty()) "" else "/${HubUrls.encodePath(dir)}"
        var pages = 0
        while (url != null) {
            if (pages == MAX_TREE_PAGES) hubResponseError("$file: not found in the first $MAX_TREE_PAGES pages of the listing")
            pages++
            val page = fetch(url, file)
            val entries = page.body as? List<*> ?: hubResponseError("$file: tree response is not a JSON array")
            for (entry in entries) {
                val e = entry as? Map<*, *> ?: hubResponseError("$file: tree entry is not a JSON object")
                if (e["path"] != file.path) continue
                if (e["type"] != "file") throw HuggingFaceNotFoundException(file, HuggingFaceNotFoundException.Kind.FILE)
                return hubEntry(file, endpoint, revision, e)
            }
            url = page.next
        }
        throw HuggingFaceNotFoundException(file, HuggingFaceNotFoundException.Kind.FILE)
    }

    private class Page(val body: Any?, val next: String?)

    /** GET [url] (on [endpoint]'s origin) with the retry policy; returns the parsed body and the next-page link. */
    private suspend fun fetch(url: String, file: HuggingFaceFile): Page {
        var failures = 0
        val headers = mapOf("Accept" to "application/json") + authHeaders()
        while (true) {
            try {
                return transport.get(url, headers) { response ->
                    val status = response.statusCode
                    if (status != HTTP_OK) {
                        throw hubError(file, status, response.header("X-Error-Code")?.trim(), token != null, url.substringBefore('?'))
                    }
                    Page(HubJson.parse(readHubBody(response, file)), nextPageUrl(response.header("Link"), endpoint, origin, file))
                }
            } catch (e: DownloadTransportException) {
                failures++
                if (failures > maxRetries) throw e
                delay(initialRetryDelay * (1 shl minOf(failures - 1, MAX_BACKOFF_SHIFT)))
            }
        }
    }

    /** Defaults of [HuggingFaceResolver]. */
    public companion object {
        /** The public Hugging Face Hub. */
        public const val DEFAULT_ENDPOINT: String = "https://huggingface.co"

        private const val EXPAND = "?expand%5B%5D=sha&expand%5B%5D=gated"
        private const val MAX_BACKOFF_SHIFT = 16
        private const val MAX_TREE_PAGES = 100
        private const val HTTP_OK = 200
        private val ENDPOINT = Regex("""^https://(?:[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?|\[[0-9A-Fa-f:.]+])(?::\d{1,5})?$""")
    }
}
