package com.donfuldauer.kggml.docs

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ModelSource
import com.donfuldauer.kggml.llama.LlamaEngine
import com.donfuldauer.kggml.models.ModelInspector

// README.md snippet for ModelSource. Compiled by :docs-snippets; see build.gradle.kts.

internal suspend fun modelSource(fd: Int, startOffset: Long, length: Long) {
    // snippet:start model-source
    // Loading from a ModelSource is experimental (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun loadPackedModel(fd: Int, startOffset: Long, length: Long): LlamaEngine {
        // `length` bytes at `startOffset` of an open file. On Android: assets.openFd("model.gguf").toModelSource()
        val source = ModelSource.FileDescriptor(fd, startOffset, length)
        val info = ModelInspector.inspect(source) // optional: header only, before loading
        println("~${info.estimatedPeakRam.totalBytes shr 20} MiB peak")
        return LlamaEngine(source) // WhisperEngine(source) and LlamaModel(source) work the same way
    }
    // snippet:end model-source
    loadPackedModel(fd, startOffset, length).close()
}
