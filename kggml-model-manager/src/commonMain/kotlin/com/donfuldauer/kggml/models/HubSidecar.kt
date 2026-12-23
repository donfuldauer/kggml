package com.donfuldauer.kggml.models

/*
 * The metadata sidecar of a model resolved from the Hugging Face Hub (#294): `<fileName>.kggml.json` next to the model
 * in a ModelCache, holding the resolution so a pinned reference resolves offline.
 *
 * Format 1: {"format":1,"endpoint":…,"repo":…,"path":…,"revision":…,"commitSha":…,"size":…,"sha256":…|null,
 * "gitBlobSha1":…,"resolvedAtMillis":…}
 */

private const val SIDECAR_FORMAT = 1L
private const val MAX_METADATA_BYTES = 64L * 1024

/** The sidecar JSON of [resolved], resolved through [endpoint] at [nowMillis]. */
internal fun sidecarJson(endpoint: String, resolved: ResolvedHuggingFaceFile, nowMillis: Long): String = HubJson.writeObject(
    listOf(
        "format" to SIDECAR_FORMAT,
        "endpoint" to endpoint,
        "repo" to resolved.file.repo,
        "path" to resolved.file.path,
        "revision" to resolved.file.revision,
        "commitSha" to resolved.commitSha,
        "size" to resolved.sizeBytes,
        "sha256" to resolved.sha256,
        "gitBlobSha1" to resolved.gitBlobSha1,
        "resolvedAtMillis" to nowMillis,
    ),
)

/**
 * The resolution stored in sidecar [json] when it is format 1 and was written for [endpoint] and exactly [file]
 * (repository, path and revision), else `null`. A corrupt sidecar is `null` too, and so is one of a pinned [file] whose
 * commit is not that revision (a commit resolves to itself).
 */
internal fun sidecarResolution(endpoint: String, file: HuggingFaceFile, json: String): ResolvedHuggingFaceFile? = try {
    val m = (HubJson.parse(json) as? Map<*, *>).orEmpty()
    val expected = listOf(
        "format" to SIDECAR_FORMAT,
        "endpoint" to endpoint,
        "repo" to file.repo,
        "path" to file.path,
        "revision" to file.revision,
    )
    if (expected.all { (key, value) -> m[key] == value }) {
        val commitSha = m.text("commitSha")
        require(!file.isPinned || commitSha == file.revision) { "commitSha" }
        ResolvedHuggingFaceFile(
            file = file,
            commitSha = commitSha,
            sizeBytes = requireNotNull(m["size"] as? Long) { "size" },
            sha256 = m["sha256"]?.let { requireNotNull(it as? String) { "sha256" } },
            gitBlobSha1 = m.text("gitBlobSha1"),
            downloadUrl = hubDownloadUrl(endpoint, file, commitSha),
            fromCache = true,
        )
    } else {
        null
    }
} catch (_: HuggingFaceResponseException) {
    null
} catch (_: IllegalArgumentException) {
    null
}

private fun Map<*, *>.text(key: String): String = requireNotNull(this[key] as? String) { key }

/** The metadata sidecar of [fileName] as text, or `null` when it is missing, unreadable or implausibly large. */
internal fun ModelCache.readMetadata(fileName: String): String? {
    val path = joinPath(directory, fileName + ModelCache.METADATA_SUFFIX)
    val size = fileSystem.size(path)
    return if (size !in 0..MAX_METADATA_BYTES) {
        null
    } else {
        try {
            fileSystem.openRead(path).use { readFully(it, size.toInt()) }
        } catch (_: ModelFileSystemException) {
            null
        }
    }
}

private fun readFully(source: ModelByteSource, size: Int): String? {
    val bytes = ByteArray(size)
    var read = 0
    while (read < size) {
        val n = source.read(read.toLong(), bytes, read, size - read)
        if (n <= 0) break
        read += n
    }
    return if (read == size) bytes.decodeToString() else null
}

/**
 * Writes the metadata sidecar of [fileName] atomically: to a `.part` file first, then moved into place. Concurrent
 * writers of one sidecar share that file, so they run one after the other.
 */
internal suspend fun ModelCache.writeMetadata(fileName: String, json: String) {
    fileSystem.createDirectories(directory)
    val path = joinPath(directory, fileName + ModelCache.METADATA_SUFFIX)
    val part = path + DownloadRequest.PARTIAL_SUFFIX
    DestinationLocks.withLock(path) {
        fileSystem.openAppend(part, truncate = true).use { sink ->
            sink.write(json.encodeToByteArray())
            sink.flush()
        }
        fileSystem.atomicMove(part, path)
    }
}

/** Deletes the metadata sidecar of [fileName], if any (a model not resolved from the Hub has none). */
internal fun ModelCache.deleteMetadata(fileName: String) {
    val _ = fileSystem.delete(joinPath(directory, fileName + ModelCache.METADATA_SUFFIX)) // absent: nothing to do
}
