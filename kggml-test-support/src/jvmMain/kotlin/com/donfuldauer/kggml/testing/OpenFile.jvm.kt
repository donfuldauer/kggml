package com.donfuldauer.kggml.testing

import java.io.FileDescriptor
import java.io.FileInputStream

public actual class OpenFile actual constructor(path: String) : AutoCloseable {
    private val stream = FileInputStream(path)

    /** Java hides the number: `jvmTest` opens `java.io` for this (`--add-opens`, KggmlKmpLibraryPlugin). */
    public actual val fd: Int = FileDescriptor::class.java.getDeclaredField("fd").run {
        isAccessible = true
        getInt(stream.fd)
    }

    actual override fun close(): Unit = stream.close()
}

public actual val fileDescriptorsSupported: Boolean = !System.getProperty("os.name").startsWith("Windows")
