package com.donfuldauer.kggml.core

/**
 * Where an engine reads its model from: a file by path, a byte range of an open file, or memory. Accepted by the
 * `WhisperEngine`, `LlamaEngine` and `LlamaModel` factories and by `ModelInspector`.
 *
 * On Android, `AssetFileDescriptor.toModelSource()` and `ParcelFileDescriptor.toModelSource()` make one from an asset or
 * a document of the Storage Access Framework, without copying the model to a file first.
 *
 * Only the model itself is read from a source. Files that belong to it (a Core ML encoder, a multimodal projector, a
 * LoRA adapter, a draft model, a VAD model) still need a path, and so do the image, text-to-speech and Moonshine
 * engines.
 *
 * Experimental (#418).
 */
@ExperimentalKggmlApi
public sealed interface ModelSource {
    /**
     * The model file at [path]; the same as passing the path to the factory.
     *
     * @property path path of the model file.
     * @throws IllegalArgumentException if [path] is empty or contains a NUL character.
     */
    public class Path(public val path: String) : ModelSource {
        init {
            require(path.isNotEmpty()) { "path must not be empty" }
            require('\u0000' !in path) { "path must not contain NUL characters" }
        }

        /** Equality by [path]. */
        override fun equals(other: Any?): Boolean = other is Path && other.path == path

        /** Hash of [path]. */
        override fun hashCode(): Int = path.hashCode()

        /** The path. */
        override fun toString(): String = "ModelSource.Path($path)"
    }

    /**
     * [length] bytes at [offset] of the open file [fd]: a model packed inside a larger file, such as an uncompressed
     * asset of an APK. POSIX platforms only: on Windows a load throws [InvalidInputException].
     *
     * **Ownership.** The descriptor stays the caller's. Keep it open until the factory (or `ModelInspector.inspect`)
     * has returned or thrown, then close it whenever you like, also while the engine is in use: an engine that needs the
     * file longer holds a duplicate of its own.
     *
     * **Requirements.** [fd] must be open for reading and refer to a regular file. A pipe or a document its provider
     * streams has no offsets to read at; copy such a model to a file first. A range that ends after the file, or a model
     * that ends after the range, fails with [ModelLoadException].
     *
     * **The file must not change** while an engine or `LlamaModel` loaded from it is open, as with a model loaded by
     * path: `LlamaEngine` may keep the weights mapped from the file (`BackendConfig.useMmap = false` reads them into
     * memory instead), and `WhisperEngine.reinitialize` reads the file again. Overwriting or truncating it in place can
     * change results, fail the reload or crash the process. Copy a document that others may edit to a file of your own.
     *
     * **File offset.** Loads read at explicit positions, so the descriptor's own file offset does not matter and several
     * loads may use one descriptor at once. One exception: when `LlamaEngine` maps the model into memory and the system
     * does not let it open the file again, it moves the offset during the load and puts it back. Do not read from the
     * descriptor (or a duplicate of it) while a `LlamaEngine` or `LlamaModel` loads from it.
     *
     * @property fd the file descriptor number, `>= 0`.
     * @property offset where the model starts in the file, in bytes, `>= 0`.
     * @property length size of the model in bytes, or [TO_END] for everything from [offset] to the end of the file.
     * @throws IllegalArgumentException if a value is out of range.
     */
    public class FileDescriptor(
        public val fd: Int,
        public val offset: Long = 0L,
        public val length: Long = TO_END,
    ) : ModelSource {
        init {
            require(fd >= 0) { "fd must be >= 0, was $fd" }
            require(offset >= 0) { "offset must be >= 0, was $offset" }
            require(length > 0 || length == TO_END) { "length must be > 0 or TO_END, was $length" }
        }

        /** Equality by [fd], [offset] and [length]. */
        override fun equals(other: Any?): Boolean =
            other is FileDescriptor && other.fd == fd && other.offset == offset && other.length == length

        /** Hash of [fd], [offset] and [length]. */
        override fun hashCode(): Int = (fd * 31 + offset.hashCode()) * 31 + length.hashCode()

        /** The descriptor number and the range. */
        override fun toString(): String =
            "ModelSource.FileDescriptor(fd=$fd, offset=$offset, length=${if (length == TO_END) "to end" else length})"

        /** Constants of [FileDescriptor]. */
        public companion object {
            /** A [FileDescriptor.length] that reaches to the end of the file. */
            public const val TO_END: Long = -1L
        }
    }

    /**
     * A model held in memory, for small models only: the weights are copied into native memory, so during the load the
     * model takes up to three times its size (this array, a native copy on the JVM and Android, and the engine's weights).
     *
     * The array is held by reference. Do not modify it while the factory runs. `LlamaEngine` and `LlamaModel` let go of
     * it once they are loaded; `WhisperEngine` keeps it until it is closed, because `WhisperEngine.reinitialize` loads
     * the model again, so there the array must never be modified.
     *
     * On Windows, `LlamaEngine` and `LlamaModel` write the model to a temporary file for the load, which is deleted
     * afterwards: do not rely on this source there to keep a model off the disk.
     *
     * @property bytes the whole model file.
     * @throws IllegalArgumentException if [bytes] is empty.
     */
    public class Bytes(public val bytes: ByteArray) : ModelSource {
        init {
            require(bytes.isNotEmpty()) { "bytes must not be empty" }
        }

        /** The size, without the contents. */
        override fun toString(): String = "ModelSource.Bytes(${bytes.size} bytes)"
    }
}
