package com.donfuldauer.kggml.samples.whisper

import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.convert
import kotlinx.cinterop.usePinned
import platform.Foundation.NSData
import platform.Foundation.NSFileManager
import platform.Foundation.NSProcessInfo
import platform.Foundation.NSTemporaryDirectory
import platform.Foundation.dataWithBytes
import platform.Foundation.writeToFile

@OptIn(ExperimentalForeignApi::class)
actual object NativeTestEnvironment {
    /**
     * Apple test executables (iOS simulator, macOS) link the klibs' static libraries, so the libraries are always present
     * when tests run.
     */
    actual val requireNative: Boolean = true

    /**
     * `false`: the iOS simulator cannot allocate Metal buffers, and on macOS the tests run on CI's virtual machines,
     * where the library's own Apple engine tests stay on the CPU too.
     */
    actual val gpuBackendsUsable: Boolean = false

    actual fun writeTempFile(name: String, bytes: ByteArray): String {
        val dir = NSTemporaryDirectory() + "kggml-minimal-" + NSProcessInfo.processInfo.globallyUniqueString
        check(NSFileManager.defaultManager.createDirectoryAtPath(dir, true, null, null)) { "cannot create $dir" }
        val path = "$dir/$name"
        val written = bytes.usePinned { NSData.dataWithBytes(it.addressOf(0), bytes.size.convert()).writeToFile(path, true) }
        check(written) { "cannot write $path" }
        return path
    }

    /** Unreachable: [requireNative] is always true here, so a missing library fails instead. */
    actual fun skip(reason: String): Nothing = throw AssertionError("Apple native tests cannot be skipped: $reason")
}
