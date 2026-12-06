package com.donfuldauer.kggml.whisper

import kotlin.test.assertTrue
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.convert
import kotlinx.cinterop.usePinned
import platform.Foundation.NSData
import platform.Foundation.NSFileManager
import platform.Foundation.NSFileType
import platform.Foundation.NSFileTypeDirectory
import platform.Foundation.NSProcessInfo
import platform.Foundation.NSTemporaryDirectory
import platform.Foundation.dataWithBytes
import platform.Foundation.writeToFile

/**
 * [NativeWhisperEngineContract] against libkggml_whisper.a on the iOS simulator and macOS (iosSimulatorArm64Test,
 * macosArm64Test): cinterop with `usePinned` zero-copy PCM, `kggml_whisper_transcribe_with_state` with a
 * `staticCFunction` new-segment callback and a `StableRef` listener, pinned prompt tokens and the native streaming
 * resampler. Only built when the Apple static libraries exist (macOS + Xcode, scripts/ios/build-apple-static.sh).
 */
@OptIn(ExperimentalForeignApi::class)
class AppleNativeWhisperTest : NativeWhisperEngineContract() {
    override fun writeTempFile(prefix: String, bytes: ByteArray): String {
        val path = NSTemporaryDirectory() + prefix + NSProcessInfo.processInfo.globallyUniqueString + ".bin"
        val written = bytes.usePinned { NSData.dataWithBytes(it.addressOf(0), bytes.size.convert()).writeToFile(path, true) }
        assertTrue(written, "could not write $path")
        return path
    }

    override fun deleteFile(path: String) {
        NSFileManager.defaultManager.removeItemAtPath(path, null)
    }

    /**
     * The regular files in the temporary directory. Directories are left out: on macOS (macosArm64Test) the other
     * modules' test executables run in parallel with this one, share the per-user temporary directory and keep their
     * fixtures in subdirectories of it, which may appear while this test runs (issue #93).
     */
    override fun temporaryFileNames(): Set<String> {
        val dir = NSTemporaryDirectory()
        val files = NSFileManager.defaultManager
        return files.contentsOfDirectoryAtPath(dir, null).orEmpty().map { it.toString() }
            .filter { name -> files.attributesOfItemAtPath(dir + name, null)?.get(NSFileType) != NSFileTypeDirectory }
            .toSet()
    }
}
