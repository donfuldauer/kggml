package com.donfuldauer.kggml.diffusion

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

/**
 * [NativeDiffusionEngineContract] against libkggml_diffusion.a on the iOS simulator and macOS (cinterop).
 * Only built when the Apple static libraries exist (macOS + Xcode, scripts/ios/build-apple-static.sh).
 */
@OptIn(ExperimentalForeignApi::class)
class AppleNativeDiffusionTest : NativeDiffusionEngineContract() {
    override fun writeTempFile(prefix: String, bytes: ByteArray): String {
        val path = fixtureDirectory() + prefix + NSProcessInfo.processInfo.globallyUniqueString + ".gguf"
        val written = if (bytes.isEmpty()) {
            NSFileManager.defaultManager.createFileAtPath(path, null, null)
        } else {
            bytes.usePinned { NSData.dataWithBytes(it.addressOf(0), bytes.size.convert()).writeToFile(path, true) }
        }
        assertTrue(written, "could not write $path")
        return path
    }

    /**
     * The fixtures live in a subdirectory of their own, not in the per-user temporary directory itself: on macOS
     * (macosArm64Test) Gradle runs the modules' test executables in parallel and they share that directory, where the
     * whisper contract asserts that no temporary files appear (issue #93).
     */
    private fun fixtureDirectory(): String {
        val dir = NSTemporaryDirectory() + "kggml-diffusion-tests/"
        NSFileManager.defaultManager.createDirectoryAtPath(dir, true, null, null)
        return dir
    }

    override fun deleteFile(path: String) {
        NSFileManager.defaultManager.removeItemAtPath(path, null)
    }

    override fun directoryPath(): String = NSTemporaryDirectory()
}
