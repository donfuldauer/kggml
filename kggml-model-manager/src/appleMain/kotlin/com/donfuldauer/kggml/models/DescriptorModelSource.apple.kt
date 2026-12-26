package com.donfuldauer.kggml.models

import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.convert
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import platform.posix.EINTR
import platform.posix.S_IFMT
import platform.posix.S_IFREG
import platform.posix.close
import platform.posix.dup
import platform.posix.errno
import platform.posix.fstat
import platform.posix.pread
import platform.posix.stat
import platform.posix.strerror

@OptIn(ExperimentalForeignApi::class)
internal actual fun openDescriptor(fd: Int): ModelByteSource = memScoped {
    val copy = dup(fd)
    if (copy < 0) throw ModelFileSystemException("cannot open file descriptor $fd: ${lastErrorText()}")
    val info = alloc<stat>()
    val problem = when {
        fstat(copy, info.ptr) != 0 -> lastErrorText()
        (info.st_mode.toInt() and S_IFMT) != S_IFREG -> "not a regular file"
        else -> null
    }
    if (problem != null) {
        val _ = close(copy) // never read from
        throw ModelFileSystemException("cannot open file descriptor $fd: $problem")
    }
    PosixDescriptorSource(copy, info.st_size)
}

@OptIn(ExperimentalForeignApi::class)
private fun lastErrorText(): String = strerror(errno)?.toKString() ?: "errno $errno"

@OptIn(ExperimentalForeignApi::class)
private class PosixDescriptorSource(private var fd: Int, override val size: Long) : ModelByteSource {
    override fun read(position: Long, buffer: ByteArray, offset: Int, length: Int): Int {
        if (fd < 0) throw ModelFileSystemException("source is closed")
        if (length == 0) return 0
        while (true) {
            val n = buffer.usePinned { pread(fd, it.addressOf(offset), length.convert(), position) }.toInt()
            if (n > 0) return n
            if (n == 0) return -1
            if (errno != EINTR) throw ModelFileSystemException("read failed: ${lastErrorText()}")
        }
    }

    override fun close() {
        if (fd >= 0) {
            val _ = close(fd) // read-only: a failing close() cannot lose data
        }
        fd = -1
    }
}
