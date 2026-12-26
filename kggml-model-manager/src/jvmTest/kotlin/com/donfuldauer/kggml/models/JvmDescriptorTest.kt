package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.core.ModelSource
import java.io.File
import java.io.FileDescriptor
import java.io.FileInputStream
import java.io.FilterInputStream
import java.io.RandomAccessFile
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertTrue

/** [ModelInspector] on a real file descriptor (#418). */
class JvmDescriptorTest {
    private val windows = System.getProperty("os.name").startsWith("Windows")

    /** Needs `--add-opens` for `java.io` (KggmlKmpLibraryPlugin). */
    private fun number(descriptor: FileDescriptor): Int = FileDescriptor::class.java.getDeclaredField("fd").run {
        isAccessible = true
        getInt(descriptor)
    }

    @Test
    fun inspectsAModelInsideAnOpenFile() {
        if (windows) {
            assertFailsWith<ModelFileSystemException> { ModelInspector.inspect(ModelSource.FileDescriptor(0)) }
            return
        }
        val model = tinyWhisperGgml()
        val file = File.createTempFile("kggml-container-", ".bin")
        try {
            file.writeBytes(ByteArray(33) + model + ByteArray(50))
            RandomAccessFile(file, "r").use { open ->
                open.seek(17)
                val fd = number(open.fd)
                val info = ModelInspector.inspect(ModelSource.FileDescriptor(fd, 33, model.size.toLong()))
                assertIs<ModelHeaderInfo.Whisper>(info)
                assertEquals(17L, open.filePointer, "the caller's file offset moved")
                assertEquals(0, open.read(), "the caller's descriptor was closed")
                assertFailsWith<ModelFormatException> { ModelInspector.inspect(ModelSource.FileDescriptor(fd)) }
                assertFailsWith<ModelFileSystemException> {
                    ModelInspector.inspect(ModelSource.FileDescriptor(fd, 33, model.size + 51L))
                }
            }
        } finally {
            file.delete()
        }
        assertFailsWith<ModelFileSystemException> { ModelInspector.inspect(ModelSource.FileDescriptor(1 shl 20)) }
    }

    @Test
    fun aPipeIsRejectedWithoutReadingIt() {
        if (windows) return
        val process = ProcessBuilder("cat").start() // its output is a pipe that stays empty
        try {
            val output = generateSequence<Any>(process.inputStream) { stream ->
                FilterInputStream::class.java.getDeclaredField("in").run {
                    isAccessible = true
                    if (stream is FilterInputStream) get(stream) else null
                }
            }.last() as FileInputStream
            val error = assertFailsWith<ModelFileSystemException> {
                ModelInspector.inspect(ModelSource.FileDescriptor(number(output.fd)))
            }
            assertTrue(error.message!!.contains("not a regular file"), error.message)
        } finally {
            process.destroy()
        }
    }
}
