package com.donfuldauer.kggml.models

import android.os.ParcelFileDescriptor
import android.system.ErrnoException
import android.system.Os
import android.system.OsConstants
import java.io.IOException

internal actual fun openDescriptor(fd: Int): ModelByteSource {
    try {
        val copy = ParcelFileDescriptor.fromFd(fd) // a duplicate of its own
        var opened = false
        try {
            val stat = Os.fstat(copy.fileDescriptor)
            if (!OsConstants.S_ISREG(stat.st_mode)) throw ModelFileSystemException("file descriptor $fd is not a regular file")
            return AndroidDescriptorSource(copy, stat.st_size).also { opened = true }
        } finally {
            if (!opened) copy.close()
        }
    } catch (e: IOException) {
        throw ModelFileSystemException("cannot open file descriptor $fd: ${e.message}", e)
    } catch (e: ErrnoException) {
        throw ModelFileSystemException("cannot open file descriptor $fd: ${e.message}", e)
    }
}

private class AndroidDescriptorSource(private val file: ParcelFileDescriptor, override val size: Long) : ModelByteSource {
    override fun read(position: Long, buffer: ByteArray, offset: Int, length: Int): Int {
        if (length == 0) return 0
        val n = try {
            Os.pread(file.fileDescriptor, buffer, offset, length, position)
        } catch (e: IOException) {
            throw ModelFileSystemException("read failed: ${e.message}", e)
        } catch (e: ErrnoException) {
            throw ModelFileSystemException("read failed: ${e.message}", e)
        }
        return if (n == 0) -1 else n
    }

    override fun close() = file.close()
}
