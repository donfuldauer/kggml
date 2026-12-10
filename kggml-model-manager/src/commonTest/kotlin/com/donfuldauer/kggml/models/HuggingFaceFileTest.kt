package com.donfuldauer.kggml.models

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class HuggingFaceFileTest {
    private val sha = HubFixtures.COMMIT

    @Test
    fun acceptsValidReferences() {
        val f = HuggingFaceFile("ggml-org/SmolVLM-256M-Instruct-GGUF", "q4/model.gguf")
        assertEquals("main", f.revision)
        assertEquals("model.gguf", f.fileName)
        assertFalse(f.isPinned)
        assertTrue(HuggingFaceFile("a/b", "x.bin", sha).isPinned)
        assertFalse(HuggingFaceFile("a/b", "x.bin", sha.uppercase()).isPinned, "commit SHAs are lowercase")
        assertFalse(HuggingFaceFile("a/b", "x.bin", sha.dropLast(1)).isPinned)
        HuggingFaceFile("a.b_c-d/E9", "dir/sub/x y.gguf", "refs/pr/1")
        HuggingFaceFile("a/b", "x", "v1.0")
    }

    @Test
    fun rejectsMalformedRepos() {
        listOf("", "a", "a/b/c", "/b", "a/", "-a/b", "a/b-", "a/b..c", "a b/c", "a/b@c", "a/" + "x".repeat(97)).forEach {
            assertFailsWith<IllegalArgumentException>(it) { HuggingFaceFile(it, "f") }
        }
        HuggingFaceFile("a/" + "x".repeat(96), "f")
    }

    @Test
    fun rejectsMalformedPaths() {
        listOf("", " ", "/f", "a//b", "a/./b", "../f", "a/..", "a\\b", "a/", "f\u0000", "f\n", "f\u007f").forEach {
            assertFailsWith<IllegalArgumentException>(it) { HuggingFaceFile("a/b", it) }
        }
    }

    @Test
    fun rejectsMalformedRevisions() {
        listOf("", "  ", "a/../b", "..", "x\r\n", "x\t").forEach {
            assertFailsWith<IllegalArgumentException>(it) { HuggingFaceFile("a/b", "f", it) }
        }
    }

    @Test
    fun parsesHfReferences() {
        assertEquals(HuggingFaceFile("o/n", "d/f.gguf"), HuggingFaceFile.parse("hf://o/n/d/f.gguf"))
        assertEquals(HuggingFaceFile("o/n", "f.gguf", "v2"), HuggingFaceFile.parse("hf://o/n@v2/f.gguf"))
        assertEquals(HuggingFaceFile("o/n", "f.gguf", "refs/pr/1"), HuggingFaceFile.parse("hf://o/n@refs%2Fpr%2F1/f.gguf"))
        assertEquals(HuggingFaceFile("o/n", "f.gguf", sha), HuggingFaceFile.parse("  hf://o/n@$sha/f.gguf "))
    }

    @Test
    fun parsesHubUrls() {
        val base = "https://huggingface.co/ggerganov/whisper.cpp"
        assertEquals(
            HuggingFaceFile("ggerganov/whisper.cpp", "ggml-tiny.en.bin"),
            HuggingFaceFile.parse("$base/resolve/main/ggml-tiny.en.bin?download=true"),
        )
        assertEquals(
            HuggingFaceFile("ggerganov/whisper.cpp", "dir/a b.bin", "refs/pr/1"),
            HuggingFaceFile.parse("$base/blob/refs%2Fpr%2F1/dir/a%20b.bin#L1"),
        )
        assertEquals(
            HuggingFaceFile("o/n", "f", sha),
            HuggingFaceFile.parse("HTTPS://HuggingFace.co/o/n/resolve/$sha/f"),
        )
    }

    @Test
    fun rejectsOtherReferences() {
        listOf(
            "o/n/f",
            "hf://o/n",
            "hf://o",
            "http://huggingface.co/o/n/resolve/main/f",
            "https://example.com/o/n/resolve/main/f",
            "https://huggingface.co/o/n/tree/main/f",
            "https://huggingface.co/o/n/resolve/main",
            "https://huggingface.co/datasets/o/n/resolve/main/f",
            "hf://o/n@bad%zz/f",
            "hf://o/n@%ff/f",
            "hf://o/n@x%2/f",
            "ftp://huggingface.co/o/n/resolve/main/f",
        ).forEach { assertFailsWith<IllegalArgumentException>(it) { HuggingFaceFile.parse(it) } }
    }

    @Test
    fun toStringRoundTrips() {
        listOf(
            HuggingFaceFile("o/n", "d/f.gguf"),
            HuggingFaceFile("o/n", "f.gguf", "refs/pr/1"),
            HuggingFaceFile("o/n", "f.gguf", "tag@1 ü"),
            HuggingFaceFile("o/n", "dir/a b%20.bin", sha),
        ).forEach { assertEquals(it, HuggingFaceFile.parse(it.toString())) }
        assertEquals("hf://o/n@refs%2Fpr%2F1/f.gguf", HuggingFaceFile("o/n", "f.gguf", "refs/pr/1").toString())
    }

    @Test
    fun encodesUrlParts() {
        assertEquals("refs%2Fpr%2F1", HubUrls.encodeSegment("refs/pr/1"))
        assertEquals("a%20b-._~%C3%BC%40", HubUrls.encodeSegment("a b-._~ü@"))
        assertEquals("d%201/f%2B.gguf", HubUrls.encodePath("d 1/f+.gguf"))
        assertEquals("a b/ü😀", HubUrls.decode("a%20b%2F%C3%BC😀"))
    }
}
