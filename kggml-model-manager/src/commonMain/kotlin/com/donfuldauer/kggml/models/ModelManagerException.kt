package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.core.ExperimentalKggmlApi

/** Base class of every error raised by `:kggml-model-manager`. */
public open class ModelManagerException(message: String, cause: Throwable? = null) : Exception(message, cause)

/** A model file is not a valid GGUF / Whisper `ggml` file, or its header is truncated or corrupt. */
public class ModelFormatException(message: String, cause: Throwable? = null) : ModelManagerException(message, cause)

/** A file-system operation of a [ModelFileSystem] failed. */
public class ModelFileSystemException(message: String, cause: Throwable? = null) : ModelManagerException(message, cause)

/** Base class of download failures raised by [ModelDownloader]. */
public open class ModelDownloadException(message: String, cause: Throwable? = null) :
    ModelManagerException(message, cause)

/**
 * A network-level failure (connection reset, timeout, server error) that [ModelDownloader] retries, resuming from the
 * bytes already written. [HttpTransport] implementations throw it for I/O errors.
 */
public class DownloadTransportException(message: String, cause: Throwable? = null) :
    ModelDownloadException(message, cause)

/**
 * The server answered with an HTTP status that cannot be retried (for example 403 or 404). The message names the URL
 * without its user info, query and fragment, which can hold credentials.
 *
 * @property statusCode the HTTP status code.
 * @property url the requested URL, credentials included.
 */
public class DownloadHttpException(public val statusCode: Int, public val url: String) :
    ModelDownloadException("HTTP $statusCode for ${UrlPolicy.redact(url)}")

/** The server answered in a way that breaks the HTTP Range protocol (for example a `Content-Range` at the wrong offset). */
public class DownloadProtocolException(message: String) : ModelDownloadException(message)

/**
 * The downloaded size differs from the expected size or from the size the server announced.
 *
 * @property expectedBytes the expected size in bytes.
 * @property actualBytes the size actually received, in bytes.
 */
public class DownloadSizeMismatchException(public val expectedBytes: Long, public val actualBytes: Long) :
    ModelDownloadException("Expected $expectedBytes bytes but got $actualBytes")

/**
 * The SHA-256 of the downloaded file differs from the expected digest. The partial file has been deleted.
 *
 * @property expectedSha256 the expected digest (hex).
 * @property actualSha256 the digest of the downloaded bytes (hex).
 */
public class ChecksumMismatchException(public val expectedSha256: String, public val actualSha256: String) :
    ModelDownloadException("SHA-256 mismatch: expected $expectedSha256, got $actualSha256")

/** Base class of the errors raised by [HuggingFaceResolver] for an answer of the Hugging Face Hub. */
@ExperimentalKggmlApi
public open class HuggingFaceException(message: String, cause: Throwable? = null) : ModelManagerException(message, cause)

/**
 * The Hub has no such repository, revision or file (or, for [Kind.REPOSITORY] without a token, the repository is
 * private: the Hub answers both with HTTP 401).
 *
 * @property file the reference that was resolved.
 * @property kind what does not exist.
 */
@ExperimentalKggmlApi
public class HuggingFaceNotFoundException(public val file: HuggingFaceFile, public val kind: Kind) :
    HuggingFaceException(
        when (kind) {
            Kind.REPOSITORY -> "$file: repository ${file.repo} not found, or private: pass a token"
            Kind.REVISION -> "$file: revision '${file.revision}' not found"
            Kind.FILE -> "$file: file '${file.path}' not found at this revision"
        },
    ) {
    /** What a [HuggingFaceNotFoundException] did not find. */
    public enum class Kind {
        /** The model repository (or it is private and no token was given). */
        REPOSITORY,

        /** The branch, tag or commit. */
        REVISION,

        /** The file at that revision (or the path names a directory). */
        FILE,
    }
}

/**
 * The Hub refused access to the file.
 *
 * @property file the reference that was resolved.
 * @property statusCode the HTTP status (401 or 403); 403 when the Hub listed the file of a gated repository with its
 *   SHA-256 masked because the token (or its absence) has no access.
 * @property gated `true` when the repository is gated: accept its conditions on the Hub website with the account of
 *   the token, then retry. `false` when the token was rejected or lacks permission.
 */
@ExperimentalKggmlApi
public class HuggingFaceAccessException(
    public val file: HuggingFaceFile,
    public val statusCode: Int,
    public val gated: Boolean,
) : HuggingFaceException(
    if (gated) {
        "$file: HTTP $statusCode, gated repository: accept its conditions on the Hub and pass a token of that account"
    } else {
        "$file: HTTP $statusCode, access denied (token rejected or without access)"
    },
)

/** The Hub answered with a body or headers the resolver cannot use (malformed JSON, missing or invalid fields). */
@ExperimentalKggmlApi
public class HuggingFaceResponseException(message: String, cause: Throwable? = null) : HuggingFaceException(message, cause)
