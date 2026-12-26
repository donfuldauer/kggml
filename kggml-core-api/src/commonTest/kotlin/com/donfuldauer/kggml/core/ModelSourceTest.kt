package com.donfuldauer.kggml.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotEquals
import kotlin.test.assertSame

class ModelSourceTest {
    @Test
    fun aPathMustNameAFile() {
        assertEquals("/m.gguf", ModelSource.Path("/m.gguf").path)
        assertFailsWith<IllegalArgumentException> { ModelSource.Path("") }
        assertFailsWith<IllegalArgumentException> { ModelSource.Path("a\u0000b") }
    }

    @Test
    fun aDescriptorCoversTheWholeFileByDefault() {
        val source = ModelSource.FileDescriptor(3)
        assertEquals(0L, source.offset)
        assertEquals(ModelSource.FileDescriptor.TO_END, source.length)
        assertEquals("ModelSource.FileDescriptor(fd=3, offset=0, length=to end)", source.toString())
        assertEquals("ModelSource.FileDescriptor(fd=0, offset=5, length=7)", ModelSource.FileDescriptor(0, 5, 7).toString())
    }

    @Test
    fun aDescriptorRangeIsValidated() {
        assertFailsWith<IllegalArgumentException> { ModelSource.FileDescriptor(-1) }
        assertFailsWith<IllegalArgumentException> { ModelSource.FileDescriptor(3, offset = -1) }
        assertFailsWith<IllegalArgumentException> { ModelSource.FileDescriptor(3, length = 0) }
        assertFailsWith<IllegalArgumentException> { ModelSource.FileDescriptor(3, length = -2) }
    }

    @Test
    fun bytesAreHeldByReferenceAndNeverPrinted() {
        val bytes = byteArrayOf(1, 2, 3)
        assertSame(bytes, ModelSource.Bytes(bytes).bytes)
        assertEquals("ModelSource.Bytes(3 bytes)", ModelSource.Bytes(bytes).toString())
        assertFailsWith<IllegalArgumentException> { ModelSource.Bytes(ByteArray(0)) }
    }

    @Test
    fun pathsAndDescriptorsCompareByValue() {
        assertEquals(ModelSource.Path("a"), ModelSource.Path("a"))
        assertEquals(ModelSource.Path("a").hashCode(), ModelSource.Path("a").hashCode())
        assertNotEquals(ModelSource.Path("a"), ModelSource.Path("b"))
        val range = ModelSource.FileDescriptor(3, 4, 5)
        assertEquals(range, ModelSource.FileDescriptor(3, 4, 5))
        assertEquals(range.hashCode(), ModelSource.FileDescriptor(3, 4, 5).hashCode())
        for (other in listOf(ModelSource.FileDescriptor(2, 4, 5), ModelSource.FileDescriptor(3, 3, 5), ModelSource.FileDescriptor(3, 4))) {
            assertNotEquals(range, other)
        }
        assertNotEquals<ModelSource>(range, ModelSource.Path("a"))
    }
}
