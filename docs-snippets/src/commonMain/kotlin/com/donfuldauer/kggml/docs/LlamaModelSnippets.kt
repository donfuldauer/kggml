package com.donfuldauer.kggml.docs

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.LlamaContextConfig
import com.donfuldauer.kggml.llama.LlamaModel

// README.md snippet for sharing a model between :kggml-llama engines. Compiled by :docs-snippets; see build.gradle.kts.

internal suspend fun llamaSharedModel(modelPath: String) {
    // snippet:start llama-shared-model
    // Sharing a model is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun answerAndTitle(question: String): Pair<String, String> = LlamaModel(modelPath).use { model ->
        model.newEngine(LlamaContextConfig(contextLength = 4096)).use { answers ->
            // Its own session, the same weights.
            model.newEngine(LlamaContextConfig(contextLength = 1024)).use { titles ->
                answers.generateText(question).text to titles.generateText("A title for: $question").text
            }
        }
    }
    // snippet:end llama-shared-model
    println(answerAndTitle("What is a tide?").second)
}
