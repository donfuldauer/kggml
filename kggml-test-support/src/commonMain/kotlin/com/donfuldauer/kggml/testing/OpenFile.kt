package com.donfuldauer.kggml.testing

/** An open file descriptor on [path], for the tests of models loaded from a descriptor (#418). */
public expect class OpenFile(path: String) : AutoCloseable {
    /** The descriptor number. */
    public val fd: Int

    /** Closes the descriptor. Idempotent. */
    override fun close()
}

/** Whether engines can load from a file descriptor here: everywhere but on Windows. */
public expect val fileDescriptorsSupported: Boolean
