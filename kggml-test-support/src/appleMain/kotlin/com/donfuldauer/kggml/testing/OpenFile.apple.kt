package com.donfuldauer.kggml.testing

import kotlinx.cinterop.ExperimentalForeignApi
import platform.posix.O_RDONLY
import platform.posix.close
import platform.posix.open

public actual class OpenFile actual constructor(path: String) : AutoCloseable {
    @OptIn(ExperimentalForeignApi::class)
    public actual val fd: Int = open(path, O_RDONLY).also { check(it >= 0) { "cannot open $path" } }
    private var closed = false

    actual override fun close() {
        if (closed) return
        closed = true
        check(close(fd) == 0) { "cannot close $fd" }
    }
}

public actual val fileDescriptorsSupported: Boolean = true
