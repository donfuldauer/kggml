package com.donfuldauer.kggml.models

/**
 * Hand-written Hugging Face Hub API responses (#294), trimmed from the answers huggingface.co gave on 2026-12-05
 * (issue #294, "Current state"), plus a scripted [FakeHubTransport] serving them.
 */
object HubFixtures {
    const val ENDPOINT = "https://huggingface.co"
    const val REPO = "ggml-org/SmolVLM-256M-Instruct-GGUF"
    const val FILE = "SmolVLM-256M-Instruct-Q8_0.gguf"
    const val COMMIT = "b9e4379657e1450d04d02eec8e345667265b0a00"
    const val SIZE = 175054528L
    const val SHA256 = "2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65"
    const val BLOB = "4b0b6e9b7b6d2a1f6c1f8e4a1f3c0d2e5a6b7c8d"
    const val EXPAND = "?expand%5B%5D=sha&expand%5B%5D=gated"
    const val DOWNLOAD_URL = "$ENDPOINT/$REPO/resolve/$COMMIT/$FILE"

    fun revisionUrl(repo: String = REPO, revision: String = "main") = "$ENDPOINT/api/models/$repo/revision/$revision$EXPAND"
    fun treeUrl(repo: String = REPO, commit: String = COMMIT, dir: String = "") =
        "$ENDPOINT/api/models/$repo/tree/$commit" + if (dir.isEmpty()) "" else "/$dir"

    fun revision(repo: String = REPO, sha: String = COMMIT, gated: String = "false") =
        """{"_id":"6750c0a8d1c1e5a0b2f3e4d5","id":"$repo","sha":"$sha","gated":$gated}"""

    fun lfsEntry(path: String = FILE, size: Long = SIZE, sha256: String = SHA256, lfsSize: Long = size, oid: String = BLOB) =
        """{"type":"file","oid":"$oid","size":$size,"lfs":{"oid":"$sha256","size":$lfsSize,"pointerSize":134},""" +
            """"xetHash":"0f1e2d3c","path":"$path"}"""

    fun gitEntry(path: String = "README.md", size: Long = 268) =
        """{"type":"file","oid":"73eb67a1b2c3d4e5f60718293a4b5c6d7e8f9012","size":$size,"path":"$path"}"""

    fun dirEntry(path: String = "original") =
        """{"type":"directory","oid":"1111111111111111111111111111111111111111","size":0,"path":"$path"}"""

    /** The SmolVLM root listing: a directory, a non-LFS README, the mmproj and the model. */
    val rootTree = listOf(
        dirEntry(),
        gitEntry(),
        lfsEntry(
            "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf",
            103769856,
            "7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd",
        ),
        lfsEntry(),
    ).joinToString(",", "[", "]")

    const val MASKED = "****************************************************************"

    /** A Hub serving the SmolVLM revision `main` and its root listing. */
    fun smolVlmHub(): FakeHubTransport = FakeHubTransport().apply {
        json(revisionUrl(), revision())
        json(treeUrl(), rootTree)
    }
}

/** Routes exact URLs to scripted responses and records every request. Unknown URLs answer 404 without a code. */
class FakeHubTransport : HttpTransport {
    /** One scripted answer. */
    data class Reply(val status: Int, val headers: Map<String, String> = emptyMap(), val body: ByteArray = ByteArray(0)) {
        companion object {
            fun json(body: String, status: Int = 200, headers: Map<String, String> = emptyMap()) =
                Reply(status, headers, body.encodeToByteArray())
        }
    }

    /** A network failure instead of a response. */
    object Fail

    data class Request(val url: String, val headers: Map<String, String>)

    val requests = ArrayList<Request>()

    /** Per-URL answers; the queue's last answer repeats. Entries are [Reply] or [Fail]. */
    val routes = HashMap<String, ArrayDeque<Any>>()

    fun json(url: String, body: String, status: Int = 200, headers: Map<String, String> = emptyMap()) =
        route(url, Reply.json(body, status, headers))

    fun route(url: String, vararg replies: Any) {
        routes.getOrPut(url) { ArrayDeque() }.addAll(replies)
    }

    override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
        requests += Request(url, headers)
        val queue = routes[url]
        val reply = when {
            queue == null || queue.isEmpty() -> Reply(404)
            queue.size == 1 -> queue.first()
            else -> queue.removeFirst()
        }
        if (reply === Fail) throw DownloadTransportException("connection refused")
        reply as Reply
        val lower = reply.headers.mapKeys { it.key.lowercase() }
        var pos = 0
        return handle(
            object : HttpResponse {
                override val statusCode = reply.status
                override fun header(name: String) = lower[name.lowercase()]
                override suspend fun read(buffer: ByteArray): Int {
                    if (pos >= reply.body.size) return -1
                    val n = minOf(buffer.size, reply.body.size - pos)
                    reply.body.copyInto(buffer, 0, pos, pos + n)
                    pos += n
                    return n
                }
            },
        )
    }
}
