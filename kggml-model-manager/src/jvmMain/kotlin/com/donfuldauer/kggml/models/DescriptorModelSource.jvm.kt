package com.donfuldauer.kggml.models

import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.file.Files
import java.nio.file.Path

/**
 * Java cannot wrap a descriptor number, but Linux and macOS name every open descriptor `/dev/fd/<number>`. Linux opens
 * the file again under that name, which checks the file's permissions again and would block on a pipe.
 */
internal actual fun openDescriptor(fd: Int): ModelByteSource {
    val name = "/dev/fd/$fd"
    val problem = when {
        System.getProperty("os.name").startsWith("Windows") ->
            "reading a model from a file descriptor is not supported on Windows"
        !Files.isRegularFile(Path.of(name)) -> "file descriptor $fd is not open or not a regular file"
        else -> null
    }
    if (problem != null) throw ModelFileSystemException(problem)
    try {
        val file = RandomAccessFile(name, "r")
        var opened = false
        try {
            return JvmDescriptorSource(file, file.channel.size()).also { opened = true }
        } finally {
            if (!opened) file.close()
        }
    } catch (e: IOException) {
        throw ModelFileSystemException("cannot open file descriptor $fd: ${e.message}", e)
    }
}

/** Reads at explicit positions only: on macOS [file] shares its offset with the caller's descriptor. */
private class JvmDescriptorSource(private val file: RandomAccessFile, override val size: Long) : ModelByteSource {
    override fun read(position: Long, buffer: ByteArray, offset: Int, length: Int): Int = try {
        file.channel.read(ByteBuffer.wrap(buffer, offset, length), position)
    } catch (e: IOException) {
        throw ModelFileSystemException("read failed: ${e.message}", e)
    }

    override fun close() = file.close()
}
