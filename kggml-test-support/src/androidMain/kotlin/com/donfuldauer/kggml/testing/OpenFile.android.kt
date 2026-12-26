package com.donfuldauer.kggml.testing

import android.os.ParcelFileDescriptor
import java.io.File

public actual class OpenFile actual constructor(path: String) : AutoCloseable {
    private val file = ParcelFileDescriptor.open(File(path), ParcelFileDescriptor.MODE_READ_ONLY)

    public actual val fd: Int = file.fd

    actual override fun close(): Unit = file.close()
}

public actual val fileDescriptorsSupported: Boolean = true
