package com.donfuldauer.kggml.models

import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import kotlinx.cinterop.ExperimentalForeignApi
import platform.Foundation.NSFileManager
import platform.Foundation.NSTemporaryDirectory
import platform.Foundation.NSUUID
import platform.posix.fopen

/** [PosixModelFileSystem] on a real temporary directory. */
@OptIn(ExperimentalForeignApi::class)
class PosixModelFileSystemTest {
    private val fs = PosixModelFileSystem
    private val dir = joinPath(NSTemporaryDirectory(), "kggml-fs-${NSUUID().UUIDString}")

    @BeforeTest
    fun setUp() = fs.createDirectories(dir)

    @AfterTest
    fun tearDown() {
        val _ = NSFileManager.defaultManager.removeItemAtPath(dir, null)
    }

    @Test
    fun syncWritesEverythingAndKeepsTheSinkUsable() {
        val path = joinPath(dir, "synced.bin")
        fs.openAppend(path).use { sink ->
            sink.write(byteArrayOf(1, 2))
            sink.sync()
            assertEquals(2L, fs.size(path))
            sink.write(byteArrayOf(3))
        }
        assertEquals(Sha256.hashHex(byteArrayOf(1, 2, 3)), Sha256.hashFileHex(fs, path))
        val closed = fs.openAppend(path).apply { close() }
        assertFailsWith<ModelFileSystemException> { closed.sync() }
    }

    @Test
    fun aReadErrorIsNotTheEndOfTheFile() {
        // Reading a directory fails with EISDIR, like a disk that fails in the middle of a file (#533).
        val file = assertNotNull(fopen(dir, "rb"))
        PosixModelFileSystem.PosixSource(file, size = 100).use { source ->
            repeat(2) {
                val e = assertFailsWith<ModelFileSystemException> { source.read(0, ByteArray(10), 0, 10) }
                assertTrue("read failed" in e.message.orEmpty(), e.message)
            }
        }
    }

    @Test
    fun aDirectoryCannotBeOpenedForReading() {
        val e = assertFailsWith<ModelFileSystemException> { fs.openRead(dir) }
        assertTrue("not a regular file" in e.message.orEmpty(), e.message)
    }
}
