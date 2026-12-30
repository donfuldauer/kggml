package com.donfuldauer.kggml.models

/** In-memory [ModelFileSystem]. Directories are implicit except those created explicitly. */
class FakeFileSystem : ModelFileSystem {
    val files = LinkedHashMap<String, ByteArray>()
    val directories = HashSet<String>()
    val modified = HashMap<String, Long>()
    var failMoves = false

    /** Every `sync:<path>` and `move:<target>`, in order. */
    val events = ArrayList<String>()

    /** Paths whose readers end after this many bytes, whatever their size. */
    val shortReads = HashMap<String, Int>()

    /** Called with the path before every [delete]. */
    var onDelete: (String) -> Unit = {}

    /** Paths whose [delete] fails (returns `false`, the file stays). */
    val undeletable = HashSet<String>()

    override fun exists(path: String) = path in files || path in directories
    override fun size(path: String) = files[path]?.size?.toLong() ?: -1L
    override fun lastModifiedMillis(path: String) = modified[path] ?: 0L
    override fun createDirectories(path: String) {
        directories += path
    }
    override fun list(directory: String): List<String> {
        val prefix = if (directory.endsWith("/")) directory else "$directory/"
        return files.keys.filter { it.startsWith(prefix) && '/' !in it.removePrefix(prefix) }.map { it.removePrefix(prefix) }.sorted()
    }
    override fun delete(path: String): Boolean {
        onDelete(path)
        if (path in undeletable) return false
        return files.remove(path) != null
    }
    override fun atomicMove(source: String, target: String) {
        events += "move:$target"
        if (failMoves) throw ModelFileSystemException("move failed")
        files[target] = files.remove(source) ?: throw ModelFileSystemException("no $source")
    }
    override fun openRead(path: String): ModelByteSource {
        val bytes = files[path] ?: throw ModelFileSystemException("no $path")
        val end = shortReads[path] ?: return ByteArrayModelSource(bytes)
        val readable = ByteArrayModelSource(bytes.copyOf(end))
        return object : ModelByteSource by readable {
            override val size: Long = bytes.size.toLong()
        }
    }
    override fun openAppend(path: String, truncate: Boolean): FileSink {
        if (truncate || path !in files) files[path] = ByteArray(0)
        return object : FileSink {
            override fun write(buffer: ByteArray, offset: Int, length: Int) {
                files[path] = files.getValue(path) + buffer.copyOfRange(offset, offset + length)
            }
            override fun flush() = Unit
            override fun sync() {
                events += "sync:$path"
            }
            override fun close() = Unit
        }
    }
}

/**
 * Scripted in-memory HTTP server for [ModelDownloader] tests. Serves [content] at any URL with Range support and
 * lets tests inject failures per request.
 */
class FakeHttpServer(var content: ByteArray) : HttpTransport {
    /** What the server does for one request. */
    sealed interface Behavior {
        /** Normal Range-aware response. */
        data object Normal : Behavior

        /** Serves the requested range but drops the connection after [bytes] body bytes. */
        data class DropAfter(val bytes: Int) : Behavior

        /** Fails before any response. */
        data object ConnectFail : Behavior

        /** Ignores Range and returns 200 with the full body. */
        data object IgnoreRange : Behavior

        /** Responds with [status], no body and [contentRange] as the `Content-Range` header, if any. */
        data class Status(val status: Int, val contentRange: String? = null) : Behavior

        /** Ignores Range: 200 without a Content-Length, whose connection fails right after the last body byte. */
        data object IgnoreRangeDropAtEnd : Behavior

        /** 206 with a Content-Range starting at a wrong offset. */
        data object WrongOffset : Behavior

        /** 206 without a total (`bytes a-b/ *`). */
        data object UnknownTotal : Behavior

        /** 206 without a Content-Range header. */
        data object NoContentRange : Behavior

        /** 206 declaring the requested range with an unknown total (`bytes a-b/ *`), whose body ends after [bytes]. */
        data class ShortBody(val bytes: Int) : Behavior

        /** Ignores Range: 200 announcing the full Content-Length, whose body ends after [bytes]. */
        data class IgnoreRangeShortBody(val bytes: Int) : Behavior

        /** Ignores Range: 200 without a Content-Length, whose body ends after [bytes]. */
        data class IgnoreRangeUnannounced(val bytes: Int) : Behavior
    }

    val requests = ArrayList<Map<String, String>>()
    val script = ArrayDeque<Behavior>()
    var readSize = 7

    override suspend fun <T> get(url: String, headers: Map<String, String>, handle: suspend (HttpResponse) -> T): T {
        requests += headers
        val behavior = script.removeFirstOrNull() ?: Behavior.Normal
        if (behavior == Behavior.ConnectFail) throw DownloadTransportException("connection refused")
        if (behavior is Behavior.Status) {
            val statusHeaders = behavior.contentRange?.let { mapOf("content-range" to it) }.orEmpty()
            return handle(response(behavior.status, ByteArray(0), statusHeaders))
        }
        if (behavior == Behavior.IgnoreRangeDropAtEnd) return handle(response(200, content, emptyMap(), dropAfter = content.size))
        if (behavior == Behavior.IgnoreRange) {
            return handle(response(200, content, mapOf("content-length" to content.size.toString())))
        }
        if (behavior is Behavior.IgnoreRangeShortBody) {
            return handle(response(200, content.copyOf(behavior.bytes), mapOf("content-length" to content.size.toString())))
        }
        if (behavior is Behavior.IgnoreRangeUnannounced) return handle(response(200, content.copyOf(behavior.bytes), emptyMap()))
        val range = headers["Range"]?.let { Regex("""bytes=(\d+)-(\d+)""").matchEntire(it) }
        if (range == null) return handle(response(200, content, mapOf("content-length" to content.size.toString())))
        val first = range.groupValues[1].toLong()
        val last = minOf(range.groupValues[2].toLong(), content.size - 1L)
        if (first >= content.size) {
            return handle(response(416, ByteArray(0), mapOf("content-range" to "bytes */${content.size}")))
        }
        val body = content.copyOfRange(first.toInt(), last.toInt() + 1)
        val headerFirst = if (behavior == Behavior.WrongOffset) first + 1 else first
        val total = if (behavior == Behavior.UnknownTotal) "*" else content.size.toString()
        val respHeaders = if (behavior ==
            Behavior.NoContentRange
        ) {
            emptyMap()
        } else {
            mapOf("content-range" to "bytes $headerFirst-$last/$total")
        }
        if (behavior is Behavior.ShortBody) {
            return handle(response(206, body.copyOf(behavior.bytes), mapOf("content-range" to "bytes $first-$last/*")))
        }
        val drop = (behavior as? Behavior.DropAfter)?.bytes
        return handle(response(206, body, respHeaders, drop))
    }

    private fun response(status: Int, body: ByteArray, headers: Map<String, String>, dropAfter: Int? = null) = object : HttpResponse {
        var pos = 0
        override val statusCode = status
        override fun header(name: String) = headers[name.lowercase()]
        override suspend fun read(buffer: ByteArray): Int {
            if (dropAfter != null && pos >= dropAfter) throw DownloadTransportException("connection reset")
            if (pos >= body.size) return -1
            var n = minOf(buffer.size, readSize, body.size - pos)
            if (dropAfter != null) n = minOf(n, dropAfter - pos)
            body.copyInto(buffer, 0, pos, pos + n)
            pos += n
            return n
        }
    }
}
