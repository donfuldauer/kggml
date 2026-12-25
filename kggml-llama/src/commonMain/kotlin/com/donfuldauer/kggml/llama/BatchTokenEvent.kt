package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.TokenEvent

/**
 * An event of one sequence of [LlamaEngine.generateBatch] or [LlamaEngine.generateContinuations].
 *
 * Experimental: new in 0.7 (#421).
 *
 * @property sequence the sequence: the index of its prompt, or of the continuation.
 * @property event the event, as [LlamaEngine.generate] would send it for that sequence alone.
 */
@ExperimentalKggmlApi
public data class BatchTokenEvent(val sequence: Int, val event: TokenEvent)
