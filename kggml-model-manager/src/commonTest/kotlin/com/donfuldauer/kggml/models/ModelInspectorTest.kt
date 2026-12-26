package com.donfuldauer.kggml.models

import com.donfuldauer.kggml.core.ModelSource
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs

class ModelInspectorTest {
    @Test
    fun detectsFormats() {
        val gguf = ModelInspector.inspect(ByteArrayModelSource(tinyLlamaGguf()))
        assertIs<ModelHeaderInfo.Gguf>(gguf)
        assertEquals(ModelFormat.GGUF, gguf.format)
        assertEquals("Q4_K_M", gguf.quantization)
        assertEquals(64L, gguf.contextLength)
        assertEquals(gguf.header.parameterCount, gguf.parameterCount)
        assertEquals(estimateLlmPeakRam(gguf.header), gguf.estimatedPeakRam)

        val whisper = ModelInspector.inspect(ByteArrayModelSource(tinyWhisperGgml()))
        assertIs<ModelHeaderInfo.Whisper>(whisper)
        assertEquals(ModelFormat.WHISPER_GGML, whisper.format)
        assertEquals("F16", whisper.quantization)
        assertEquals(448L, whisper.contextLength)
        assertEquals(whisper.header.parameterCount, whisper.parameterCount)
        assertEquals(estimateWhisperPeakRam(whisper.header), whisper.estimatedPeakRam)
    }

    @Test
    fun rejectsUnknownOrShortFiles() {
        assertFailsWith<ModelFormatException> { ModelInspector.inspect(ByteArrayModelSource(ByteArray(3))) }
        assertFailsWith<ModelFormatException> { ModelInspector.inspect(ByteArrayModelSource("PK\u0003\u0004rest".encodeToByteArray())) }
    }

    @Test
    fun inspectsFilesThroughTheFileSystem() {
        val fs = FakeFileSystem()
        fs.files["/models/w.bin"] = tinyWhisperGgml()
        assertIs<ModelHeaderInfo.Whisper>(ModelInspector.inspectFile("/models/w.bin", fs))
        assertFailsWith<ModelFileSystemException> { ModelInspector.inspectFile("/missing", fs) }
    }

    @Test
    fun inspectsModelSources() {
        val fs = FakeFileSystem()
        fs.files["/models/w.bin"] = tinyWhisperGgml()
        assertIs<ModelHeaderInfo.Whisper>(ModelInspector.inspect(ModelSource.Path("/models/w.bin"), fs))
        assertIs<ModelHeaderInfo.Gguf>(ModelInspector.inspect(ModelSource.Bytes(tinyLlamaGguf())))
    }

    @Test
    fun aRangeOfAFileIsAModelOfItsOwn() {
        val model = tinyLlamaGguf()
        val file = ByteArrayModelSource(ByteArray(33) { 9 } + model + ByteArray(50) { 9 })
        val toEnd = ModelSource.FileDescriptor.TO_END

        val range = RangeModelSource(file, 33, model.size.toLong())
        assertEquals(model.size.toLong(), range.size)
        assertIs<ModelHeaderInfo.Gguf>(ModelInspector.inspect(range))
        val buffer = ByteArray(100)
        assertEquals(10, range.read(model.size - 10L, buffer, 0, 100), "never past the range")
        assertEquals(-1, range.read(model.size.toLong(), buffer, 0, 100))
        assertEquals(model.size + 50L, RangeModelSource(file, 33, toEnd).size)

        assertFailsWith<ModelFileSystemException> { RangeModelSource(file, 33, model.size + 51L) }
        assertFailsWith<ModelFileSystemException> { RangeModelSource(file, file.size, toEnd) }
        assertFailsWith<ModelFileSystemException> { RangeModelSource(file, Long.MAX_VALUE, toEnd) }
        assertFailsWith<ModelFormatException> { ModelInspector.inspect(RangeModelSource(file, 33, 100)) }
    }
}
