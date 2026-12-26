package com.donfuldauer.kggml.models

import android.os.ParcelFileDescriptor
import android.system.ErrnoException
import android.system.Os
import android.system.OsConstants
import java.io.IOException

internal actual fun openDescriptor(fd: Int): ModelByteSource = ioOrThrow("cannot open file descriptor $fd") {
    val copy = ParcelFileDescriptor.fromFd(fd) // a duplicate of its own
    var opened = false
    try {
        val stat = Os.fstat(copy.fileDescriptor)
        if (!OsConstants.S_ISREG(stat.st_mode)) throw IOException("not a regular file")
        AndroidDescriptorSource(copy, stat.st_size).also { opened = true }
    } finally {
        if (!opened) copy.close()
    }
}

/** Runs [block], turning its I/O errors into a [ModelFileSystemException] that says [what] failed. */
private inline fun <T> ioOrThrow(what: String, block: () -> T): T = try {
    block()
} catch (e: IOException) {
    throw ModelFileSystemException("$what: ${e.message}", e)
} catch (e: ErrnoException) {
    throw ModelFileSystemException("$what: ${e.message}", e)
}

private class AndroidDescriptorSource(private val file: ParcelFileDescriptor, override val size: Long) : ModelByteSource {
    override fun read(position: Long, buffer: ByteArray, offset: Int, length: Int): Int {
        if (length == 0) return 0
        val n = ioOrThrow("read failed") { Os.pread(file.fileDescriptor, buffer, offset, length, position) }
        return if (n == 0) -1 else n
    }

    override fun close() = file.close()
}
