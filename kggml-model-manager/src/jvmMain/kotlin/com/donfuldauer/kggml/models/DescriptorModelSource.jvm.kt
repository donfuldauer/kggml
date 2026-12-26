package com.donfuldauer.kggml.models

import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer

/** Java cannot wrap a descriptor number, but Linux and macOS name every open descriptor `/dev/fd/<number>`. */
internal actual fun openDescriptor(fd: Int): ModelByteSource {
    if (System.getProperty("os.name").startsWith("Windows")) {
        throw ModelFileSystemException("reading a model from a file descriptor is not supported on Windows")
    }
    try {
        val file = RandomAccessFile("/dev/fd/$fd", "r")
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
