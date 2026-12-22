package com.donfuldauer.kggml.models

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class ModelCacheTest {
    private val fs = FakeFileSystem()
    private var now = 1_000L
    private fun cache(max: Long = Long.MAX_VALUE) = ModelCache("/c", fs, max) { now }

    private fun put(name: String, size: Int, modified: Long) {
        fs.files["/c/$name"] = ByteArray(size)
        fs.modified["/c/$name"] = modified
    }

    @Test
    fun listsCompleteFilesLeastRecentlyUsedFirst() {
        put("b.gguf", 10, 20)
        put("a.gguf", 5, 10)
        put("c.gguf.part", 99, 0)
        val c = cache()
        assertEquals(listOf("a.gguf", "b.gguf"), c.entries().map { it.fileName })
        assertEquals(15L, c.totalBytes())
        assertTrue(c.contains("a.gguf"))
        assertFalse(c.contains("c.gguf"))
        c.touch("a.gguf")
        assertEquals(listOf("b.gguf", "a.gguf"), c.entries().map { it.fileName })
        assertEquals(1_000L, c.entries().last().lastAccessMillis)
    }

    @Test
    fun trimEvictsLruButNeverPinned() {
        put("a", 40, 1)
        put("b", 40, 2)
        put("c", 40, 3)
        val c = cache(max = 100)
        val pin = c.pin("a")
        now = 0 // pinning set a's access to the old clock value; make b the LRU unpinned
        assertEquals(listOf("b"), c.trimToSize())
        assertEquals(listOf("a", "c"), c.entries().map { it.fileName }.sorted())
        assertTrue(c.entries().first { it.fileName == "a" }.pinned)
        assertEquals(listOf("c"), c.trimToSize(0))
        assertFalse(c.remove("a"), "pinned files are not removed")
        pin.close()
        pin.close() // idempotent
        assertTrue(c.remove("a"))
        assertTrue(c.entries().isEmpty())
    }

    @Test
    fun aFileReplacedAfterItsLastTouchRanksByItsModificationTime() {
        now = 1
        put("m.gguf", 60, 1)
        val c = cache(max = 100)
        c.touch("m.gguf")
        // m.gguf is downloaded again later (the new file is moved over the old one) and old.gguf is older than that.
        put("m.gguf", 60, 10)
        put("old.gguf", 60, 5)
        assertEquals(listOf("old.gguf", "m.gguf"), c.entries().map { it.fileName })
        assertEquals(10L, c.entries().last().lastAccessMillis)
        assertEquals(listOf("old.gguf"), c.trimToSize(), "the older file goes first, not the fresh download")
    }

    @Test
    fun anUnchangedFutureModificationTimeDoesNotOverrideLaterTouches() {
        put("a.gguf", 60, 1_000) // a clock skewed into the future
        put("b.gguf", 60, 1)
        val c = cache(max = 150)
        now = 100
        c.touch("a.gguf")
        now = 200
        c.touch("b.gguf")
        assertEquals(listOf("a.gguf", "b.gguf"), c.entries().map { it.fileName })
        assertEquals(100L, c.entries().first().lastAccessMillis)
        put("c.gguf", 60, 300)
        assertEquals(listOf("a.gguf"), c.trimToSize(), "a was used least recently")
    }

    @Test
    fun pinsNestAndTouchEnforcesBudget() {
        put("a", 60, 1)
        put("b", 60, 2)
        val c = cache(max = 100)
        val p1 = c.pin("b")
        val p2 = c.pin("b")
        p1.close()
        c.touch("b")
        assertEquals(listOf("b"), c.entries().map { it.fileName }, "a evicted, b still pinned by p2")
        p2.close()
        assertEquals(listOf("b"), c.trimToSize(0))
    }

    @Test
    fun pathsAndRequests() {
        val c = cache()
        assertEquals("/c/m.gguf", c.pathFor("m.gguf"))
        assertTrue("/c" in fs.directories)
        assertEquals(
            DownloadRequest("https://h/m", "/c/m.gguf", null, 5),
            c.downloadRequest("https://h/m", "m.gguf", expectedSizeBytes = 5),
        )
        assertFailsWith<IllegalArgumentException> { c.downloadRequest("http://h/m", "m.gguf") }
        assertTrue(c.downloadRequest("http://h/m", "m.gguf", allowInsecureHttp = true).allowInsecureHttp)
        listOf("", "../x", "a/b", "..", ".", "a\\b").forEach { name ->
            assertFailsWith<IllegalArgumentException>(name) { c.pathFor(name) }
        }
        assertFailsWith<IllegalArgumentException> { ModelCache("/c", fs, -1) }
        assertFailsWith<IllegalArgumentException> { c.trimToSize(-1) }
    }

    @Test
    fun clearsPartialDownloads() {
        put("a.part", 1, 0)
        put("b", 1, 0)
        assertEquals(listOf("a.part"), cache().clearPartialDownloads())
        assertEquals(listOf("/c/b"), fs.files.keys.toList())
    }

    @Test
    fun filesThatCannotBeDeletedAreSkippedByTrim() {
        put("a", 40, 1)
        put("b", 40, 2)
        put("c", 40, 3)
        val stuck = object : ModelFileSystem by fs {
            override fun delete(path: String) = path != "/c/a" && fs.delete(path)
        }
        val c = ModelCache("/c", stuck, maxBytes = 100) { now }
        assertEquals(listOf("b"), c.trimToSize(), "a (LRU) cannot be deleted, so b goes and 80 bytes remain")
        assertEquals(listOf("a", "c"), c.entries().map { it.fileName })
        assertEquals(listOf("c"), c.trimToSize(0))
        assertEquals(40L, c.totalBytes())
        assertFalse(c.remove("a"))
    }

    @Test
    fun filesThatVanishAfterListingAreIgnored() {
        put("a", 10, 1)
        put("gone", 10, 2)
        val racy = object : ModelFileSystem by fs {
            override fun size(path: String) = if (path == "/c/gone") -1L else fs.size(path)
        }
        val c = ModelCache("/c", racy) { now }
        assertEquals(listOf("a"), c.entries().map { it.fileName })
        assertEquals(10L, c.totalBytes())
        assertFalse(c.contains("gone"))
    }

    @Test
    fun removeRejectsNamesOutsideTheCache() {
        fs.files["/victim.bin"] = ByteArray(3)
        fs.files["/victim.bin${ModelCache.METADATA_SUFFIX}"] = ByteArray(3)
        val c = cache()

        for (name in listOf("../victim.bin", "..", ".", "", "a/b", "a\\b")) {
            assertFailsWith<IllegalArgumentException>(name) { c.remove(name) }
            assertFailsWith<IllegalArgumentException>(name) { c.touch(name) }
            assertFailsWith<IllegalArgumentException>(name) { c.pin(name) }
            assertFalse(c.contains(name), name)
        }
        assertTrue("/victim.bin" in fs.files)
        assertTrue("/victim.bin${ModelCache.METADATA_SUFFIX}" in fs.files)
    }

    @Test
    fun aPinnedFileKeepsItsSidecarAndAFailedDeletionItsAccessTime() {
        // #387: remove() of a pinned file deletes nothing, and a file that could not be deleted keeps its last
        // access, so the next trim still evicts the least recently used model first.
        put("a", 40, 1)
        put("b", 40, 2)
        fs.files["/c/a${ModelCache.METADATA_SUFFIX}"] = ByteArray(1)
        val c = cache()
        c.pin("a").use {
            assertFalse(c.remove("a"))
            assertTrue("/c/a${ModelCache.METADATA_SUFFIX}" in fs.files, "the pinned model's sidecar stays")
        }

        now = 5_000L
        c.touch("a") // "a" is now the most recently used
        fs.undeletable += "/c/a"
        assertFalse(c.remove("a"))
        fs.undeletable.clear()
        assertEquals(listOf("b"), c.trimToSize(40))
        assertTrue(c.contains("a"))
    }

    @Test
    fun partialDownloadNamesAreReserved() {
        val c = cache()
        assertFailsWith<IllegalArgumentException> { c.pathFor("model.part") }
        assertFailsWith<IllegalArgumentException> { c.downloadRequest("https://example.com/m", "model.part") }
        assertFailsWith<IllegalArgumentException> { c.remove("model.part") }
        put("model.part", 4, 1)
        assertFalse(c.contains("model.part"))
        assertEquals(listOf("model.part"), c.clearPartialDownloads())
    }

    @Test
    fun aFileEvictedByAConcurrentTrimIsNotReplacedByAnotherVictim() {
        put("a", 40, 1)
        put("b", 40, 2)
        put("c", 40, 3)
        val c = cache(max = 100)
        // Another trim deletes "a" after this one listed it.
        fs.onDelete = { if (it == "/c/a") fs.files -= it }
        assertEquals(emptyList(), c.trimToSize())
        assertEquals(listOf("b", "c"), c.entries().map { it.fileName })
    }
}
