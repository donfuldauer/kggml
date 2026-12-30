package com.donfuldauer.kggml.runtime

import java.io.File
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.StandardOpenOption
import java.nio.file.attribute.UserPrincipal
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** The sweep of the directories that ended processes left behind (#526), in a temporary directory of its own. */
class NativeTempDirsTest {
    private val parent: File = Files.createTempDirectory("kggml-temp-dirs-test").toFile()

    @AfterTest
    fun cleanUp() {
        parent.deleteRecursively()
    }

    /** A directory as another process leaves it: extracted libraries and, unless `null`, its [inUse] file. */
    private fun leftover(name: String, inUse: String? = ".in-use-1-1") = File(parent, name).apply {
        mkdirs()
        File(this, "ggml-base.dll").writeText("library")
        if (inUse != null) File(this, inUse).writeText("")
    }

    private val owner = Files.getOwner(parent.toPath())

    private fun sweep() = NativeTempDirs.sweep(parent.toPath(), owner)

    @Test
    fun directoriesOfEndedProcessesAreDeleted() {
        val dirs = listOf("kggml-native-1", "kggml-addon-2", "kggml-whisper-native-3", "kggml-llama_mtmd-native-4").map { leftover(it) }
        sweep()
        assertEquals(emptyList(), dirs.filter { it.exists() })
    }

    @Test
    fun aDirectoryWhoseProcessRunsIsKept() {
        val dir = leftover("kggml-native-1")
        FileChannel.open(File(dir, ".in-use-1-1").toPath(), StandardOpenOption.WRITE).use { channel ->
            channel.lock().use { sweep() }
            assertTrue(File(dir, "ggml-base.dll").isFile, "locked: in use")
        }
        sweep()
        assertFalse(dir.exists(), "unlocked: the process ended")
    }

    @Test
    fun whatIsNotKnownToBeUnusedIsKept() {
        val kept = listOf(
            leftover("kggml-native-1", inUse = null), // extracted by a version without in-use files
            leftover("kggml-fs123"),
            leftover("other-native-1"),
            leftover("kggml-native-abc"),
        )
        sweep()
        assertEquals(kept, kept.filter { File(it, "ggml-base.dll").isFile })
        sweep(missing = File(parent, "missing"))
    }

    private fun sweep(missing: File) = NativeTempDirs.sweep(missing.toPath(), owner) // must not throw

    @Test
    fun createdDirectoriesSurviveASweepOfTheirOwnProcess() {
        val first = NativeTempDirs.create("kggml-native-", parent.toPath())
        File(first, "library").writeText("loaded")
        val second = NativeTempDirs.create("kggml-whisper-native-", parent.toPath())
        sweep()
        assertTrue(File(first, "library").isFile)
        assertTrue(second.isDirectory)
        assertEquals(1, second.list().orEmpty().size, "the in-use file: ${second.list()?.toList()}")
    }

    @Test
    fun aDirectoryOfAnotherUserIsKept() {
        val dir = leftover("kggml-native-1")
        NativeTempDirs.sweep(parent.toPath(), UserPrincipal { "somebody else" })
        assertTrue(File(dir, "ggml-base.dll").isFile)
    }

    @Test
    fun aSharedParentIsSweptOnlyWhenSticky() {
        if ("unix" !in parent.toPath().fileSystem.supportedFileAttributeViews()) return // Windows
        val dir = leftover("kggml-native-1")
        Files.setAttribute(parent.toPath(), "unix:mode", 0x1FF) // 0777: others could replace the directory
        sweep()
        assertTrue(File(dir, "ggml-base.dll").isFile)
        Files.setAttribute(parent.toPath(), "unix:mode", 0x3FF) // 01777, as /tmp
        sweep()
        assertFalse(dir.exists())
    }

    @Test
    fun aLinkToADirectoryIsNotFollowed() {
        val target = Files.createTempDirectory("kggml-temp-dirs-target").toFile()
        try {
            File(target, ".in-use-1-1").writeText("")
            val link = File(parent, "kggml-native-1").toPath()
            val linked = runCatching { Files.createSymbolicLink(link, target.toPath()) }.isSuccess
            if (linked) sweep() // Windows needs a privilege to create links
            assertTrue(File(target, ".in-use-1-1").isFile)
        } finally {
            target.deleteRecursively()
        }
    }
}
