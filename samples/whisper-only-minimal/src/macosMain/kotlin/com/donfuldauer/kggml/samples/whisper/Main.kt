@file:OptIn(ExperimentalForeignApi::class)

package com.donfuldauer.kggml.samples.whisper

import kotlin.system.exitProcess
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.runBlocking
import platform.Foundation.NSData
import platform.Foundation.dataWithContentsOfFile
import platform.posix.fflush
import platform.posix.fputs
import platform.posix.memcpy
import platform.posix.stderr

/**
 * The macOS command-line sample (Kotlin/Native `macosArm64`, issue #372):
 * `whisper-only-minimal <model.bin> <audio.wav|audio.pcm> [--backend CPU_ONLY|GPU|AUTO]` transcribes the audio and
 * prints the backend it ran on, the fallback reason and every segment ([runCommandLine]). It links only `kggml-bom` +
 * `kggml-whisper` (with `kggml-runtime`), whose klibs carry their static libraries: the executable needs nothing else.
 */
fun main(args: Array<String>) {
    val status = runBlocking { runCommandLine(args.asList(), ::readFileBytes, ::println, ::printError) }
    exitProcess(status)
}

private fun printError(line: String) {
    val _ = fputs(line + "\n", stderr) // best effort: nothing to do when stderr is closed
    val _ = fflush(stderr)
}

/** The whole file at [path]; throws [IllegalStateException] when it cannot be read. */
internal fun readFileBytes(path: String): ByteArray {
    val data = NSData.dataWithContentsOfFile(path) ?: throw IllegalStateException("no such file or not readable")
    // A Kotlin array holds at most Int.MAX_VALUE bytes: refuse larger files instead of truncating the length.
    check(data.length <= Int.MAX_VALUE.toULong()) { "${data.length} bytes is too large to read" }
    val size = data.length.toInt()
    val bytes = ByteArray(size)
    if (size > 0) {
        bytes.usePinned { pinned ->
            val _ = memcpy(pinned.addressOf(0), data.bytes, data.length) // returns its destination
        }
    }
    return bytes
}
