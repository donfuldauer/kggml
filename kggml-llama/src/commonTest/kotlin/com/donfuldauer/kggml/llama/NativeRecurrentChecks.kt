package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse

/**
 * The #388 checks of [NativeLlamaEngineContract] on a recurrent model ([TinyMambaModel]) and the real library; kept
 * apart so the contract class stays readable.
 */
internal object NativeRecurrentChecks {
    private val LETTERS: LlamaGrammar = LlamaGrammar.gbnf("root ::= [a-z] root")
    private val CONTEXT = LlamaContextConfig(contextLength = 256, batchSize = 16)

    /**
     * llama_memory_recurrent cannot drop the end of a sequence: a prompt diverging inside the session used to fail with
     * InvalidInputException; now it is evaluated whole, exactly as with reuse off. Writes the model with [write] and
     * removes it with [delete].
     */
    suspend fun promptReuseStartsOverOnDivergence(write: (String, ByteArray) -> String, delete: (String) -> Unit) {
        val path = write("kggml-llama-tiny-mamba-", TinyMambaModel.bytes())
        try {
            LlamaEngine(path, BackendConfig(ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 2), CONTEXT).use { engine ->
                assertFalse(engine.supportsContextShift, "a recurrent memory cannot shift")
                val options = GenerationOptions.GREEDY.copy(maxTokens = 6, grammar = LETTERS)
                val prefix = "ab z ab z ab z"
                assertEquals(6, engine.generateText("$prefix a", options).tokens.size)
                // Diverges inside the session (the shared prefix, then another suffix), then repeats itself exactly.
                val second = engine.generateText("$prefix z", options)
                val again = engine.generateText("$prefix z", options)
                val fresh = engine.generateText("$prefix z", options.copy(reusePromptCache = false))
                assertContentEquals(fresh.tokens, second.tokens, "a full evaluation, like reuse off")
                assertContentEquals(fresh.tokens, again.tokens)
                assertEquals(engine.tokenize("$prefix z", addSpecial = true).size + 6, engine.sessionTokenCount)
            }
        } finally {
            delete(path)
        }
    }
}
