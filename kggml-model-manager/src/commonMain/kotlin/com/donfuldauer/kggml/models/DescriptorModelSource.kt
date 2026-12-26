package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.core.ModelSource

/**
 * Opens the file behind the descriptor [fd] for reading at explicit positions, without moving the descriptor's file
 * offset. Closing the result leaves [fd] open.
 *
 * @throws ModelFileSystemException if [fd] cannot be read this way.
 */
internal expect fun openDescriptor(fd: Int): ModelByteSource

/**
 * [length] bytes ([ModelSource.FileDescriptor.TO_END] = the rest) at [start] of [file], which stays the caller's to
 * close.
 *
 * @throws ModelFileSystemException if [file] does not hold the whole range.
 */
internal class RangeModelSource(private val file: ModelByteSource, private val start: Long, length: Long) : ModelByteSource {
    override val size: Long

    init {
        val available = (file.size - start).coerceAtLeast(0)
        if (available == 0L || length > available) {
            val wanted = if (length == ModelSource.FileDescriptor.TO_END) "a model" else "$length bytes"
            throw ModelFileSystemException("truncated file: $wanted at offset $start of a file of ${file.size} bytes")
        }
        size = if (length == ModelSource.FileDescriptor.TO_END) available else length
    }

    override fun read(position: Long, buffer: ByteArray, offset: Int, length: Int): Int {
        if (position >= size) return -1
        return file.read(start + position, buffer, offset, minOf(length.toLong(), size - position).toInt())
    }

    /** Does nothing: the file is the caller's. */
    override fun close(): Unit = Unit
}
