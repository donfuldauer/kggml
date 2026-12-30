package com.donfuldauer.kggml.runtime

import java.io.File
import java.io.IOException
import java.nio.channels.FileChannel
import java.nio.channels.FileLock
import java.nio.channels.OverlappingFileLockException
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.Path
import java.nio.file.StandardOpenOption
import java.nio.file.attribute.UserPrincipal

/**
 * The private temporary directories bundled native libraries are extracted to.
 *
 * They are deleted when the JVM exits, except where it cannot: Windows never deletes a DLL that is still loaded, and a
 * killed process deletes nothing. So the first [create] of a process also deletes the directories that ended processes
 * left behind (#526). Each directory holds an [IN_USE_PREFIX] file that its process keeps locked while it runs: the
 * system releases the lock however the process ends, so a directory whose file can be locked has no user any more.
 * Directories without such a file (made by Kggml 0.6 or older) are left alone, since nothing tells whether they are in use.
 */
internal object NativeTempDirs {
    private const val IN_USE_PREFIX: String = ".in-use-"
    private const val CREATE_ATTEMPTS = 3

    // Bits of a POSIX file mode: write permission of the group and of others (0022), and the sticky bit (01000).
    private const val WRITABLE_BY_OTHERS = 0x12
    private const val STICKY = 0x200
    private const val ROOT_UID = 0
    private val DIRECTORY_NAME = Regex("""kggml-(addon|(.+-)?native)-\d+""")

    /** Locks held until the process ends, by their channels. */
    private val held = mutableListOf<FileLock>()
    private var swept = false

    /**
     * This process in the name of its in-use files. It must never open its own files again: on POSIX systems closing
     * any channel of a file releases every lock the process holds on it.
     */
    private val ownFileName: String = ProcessHandle.current().let { process ->
        val started = process.info().startInstant().map { it.toEpochMilli() }.orElse(0L)
        "$IN_USE_PREFIX${process.pid()}-$started"
    }

    private val isWindows = System.getProperty("os.name").orEmpty().startsWith("Windows", ignoreCase = true)

    /** Creates a private directory named [prefix] and a number in [parent] (the system's temporary directory). */
    @Synchronized
    fun create(prefix: String, parent: Path = systemTempDir()): File {
        val dir = createMarked(prefix, parent)
        if (!swept) {
            swept = true
            ownerOf(dir)?.let { sweep(parent, it) }
        }
        return dir.toFile()
    }

    private fun createMarked(prefix: String, parent: Path): Path {
        repeat(CREATE_ATTEMPTS - 1) {
            val dir = Files.createTempDirectory(parent, prefix)
            if (markInUse(dir)) return dir
        }
        // Without its in-use file: such a directory is never swept.
        return Files.createTempDirectory(parent, prefix).apply { toFile().deleteOnExit() }
    }

    /** The owner of [path] itself, never of a link's target; `null` when the file system does not tell. */
    private fun ownerOf(path: Path): UserPrincipal? = try {
        Files.getOwner(path, LinkOption.NOFOLLOW_LINKS)
    } catch (_: IOException) {
        null
    } catch (_: UnsupportedOperationException) {
        null
    }

    /**
     * Locks the in-use file of the new [dir]; `false` when the file system has no locks, or when another process swept
     * the directory between the creation of the file and its lock.
     */
    private fun markInUse(dir: Path): Boolean {
        dir.toFile().deleteOnExit()
        val file = dir.resolve(ownFileName)
        // On Windows the file stays with the DLLs that cannot be deleted, for the next process's sweep.
        if (!isWindows) file.toFile().deleteOnExit()
        return try {
            val channel = FileChannel.open(file, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)
            val lock = lockOrClose(channel)
            if (lock != null && Files.exists(file)) held.add(lock) else false
        } catch (_: IOException) {
            val _ = file.toFile().delete() // nothing to do when it is not there
            false
        }
    }

    /**
     * Deletes the directories of [owner], this process's user, in [parent] whose process has ended. Best effort: never
     * throws. A directory of another user is left alone: that user could replace it by a link to one of [owner]'s
     * directories while it is emptied. For the same reason nothing is swept in a [parent] where others can replace
     * [owner]'s own directories.
     */
    fun sweep(parent: Path, owner: UserPrincipal) {
        try {
            // Without links, which could be pointed elsewhere while the sweep runs.
            val directory = parent.toRealPath()
            if (!keepsEntriesOf(directory, owner)) return
            Files.newDirectoryStream(directory) { DIRECTORY_NAME.matches(it.fileName.toString()) }.use { dirs ->
                for (dir in dirs) {
                    if (Files.isDirectory(dir, LinkOption.NOFOLLOW_LINKS) && ownerOf(dir) == owner) deleteIfUnused(dir)
                }
            }
        } catch (_: IOException) {
            // Not readable: nothing is swept.
        } catch (_: java.nio.file.DirectoryIteratorException) {
            // The same, while iterating.
        }
    }

    /**
     * Whether only [owner] (and root) can rename or replace [owner]'s directories in [parent]: it belongs to one of
     * them, and is sticky if others can write to it. Windows has no such mode, and its temporary directory is per user.
     */
    private fun keepsEntriesOf(parent: Path, owner: UserPrincipal): Boolean {
        if (isWindows) return true
        return try {
            val attributes = Files.readAttributes(parent, "unix:mode,uid")
            val mode = attributes["mode"] as Int
            val trustedOwner = attributes["uid"] == ROOT_UID || Files.getOwner(parent) == owner
            trustedOwner && (mode and WRITABLE_BY_OTHERS == 0 || mode and STICKY != 0)
        } catch (_: IOException) {
            false
        } catch (_: UnsupportedOperationException) {
            false
        }
    }

    private fun deleteIfUnused(dir: Path) {
        try {
            val files = Files.newDirectoryStream(dir).use { it.toList() }
            val inUse = files.singleOrNull { it.fileName.toString().startsWith(IN_USE_PREFIX) }
            if (inUse == null || inUse.fileName.toString() == ownFileName) return
            val channel = FileChannel.open(inUse, StandardOpenOption.WRITE, LinkOption.NOFOLLOW_LINKS)
            channel.use {
                val _ = lockOrClose(channel) ?: return
                // The in-use file last, so a directory that cannot be emptied now is swept again later.
                for (file in files) if (file != inUse) Files.delete(file)
                Files.delete(inUse)
            }
            Files.delete(dir)
        } catch (_: IOException) {
            // Another process is sweeping it.
        }
    }

    /** The exclusive lock of [channel]'s file, or `null` (with [channel] closed) when it is taken. */
    private fun lockOrClose(channel: FileChannel): FileLock? {
        val lock = try {
            channel.tryLock()
        } catch (_: OverlappingFileLockException) {
            null // held by this JVM through another class loader
        }
        if (lock == null) channel.close()
        return lock
    }

    private fun systemTempDir(): Path = Path.of(System.getProperty("java.io.tmpdir"))
}
