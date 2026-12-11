package com.donfuldauer.kggml.whisper

import kotlin.test.assertTrue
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

/** [NativeWhisperLanguageContract] through cinterop on the iOS simulator and macOS (see [AppleNativeWhisperTest]). */
@OptIn(ExperimentalForeignApi::class)
class AppleNativeWhisperLanguageTest : NativeWhisperLanguageContract() {
    override fun writeTempFile(prefix: String, bytes: ByteArray): String {
        val path = NSTemporaryDirectory() + prefix + NSProcessInfo.processInfo.globallyUniqueString + ".bin"
        val written = bytes.usePinned { NSData.dataWithBytes(it.addressOf(0), bytes.size.convert()).writeToFile(path, true) }
        assertTrue(written, "could not write $path")
        return path
    }

    override fun deleteFile(path: String) {
        NSFileManager.defaultManager.removeItemAtPath(path, null)
    }
}
