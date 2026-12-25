package com.donfuldauer.kggml.llama

import com.donfuldauer.kggml.testing.ConcurrentLog

/** The sequences of [FakeLlamaBridge]'s contexts (#421): which cells each holds, and what was decoded and sampled. */
internal class FakeSequences {
    /** The cells of each sequence per context, by id: copied sequences share them. */
    private val cells = HashMap<Long, HashMap<Int, List<Int>>>()
    private var nextCell = 0

    /** The number of outputs of the last decode per context. */
    val outputs = HashMap<Long, Int>()

    /** The script of the `n`-th sampler created (from 0); `null`: [FakeLlamaBridge.script] for all. */
    var scriptOf: ((sampler: Int) -> List<Int>)? = null

    /** Status of sample `i` of the `n`-th sampler (OK by default). */
    var sampleStatus: (sampler: Int, i: Int) -> Int = { _, _ -> LlamaStatus.OK }
    private val samplerNumber = HashMap<Long, Int>()

    /** Every `decodeBatch`, as (sequence, token, output) entries. */
    val batches = ConcurrentLog<List<Triple<Int, Int, Boolean>>>()

    /** Every `memorySeqCopy`, as (from, to). */
    val copies = ConcurrentLog<Pair<Int, Int>>()

    /** (sampler number, output) of every sample taken from a numbered output. */
    val samples = ConcurrentLog<Pair<Int, Int>>()

    /** Cells of [context] any sequence uses. */
    fun usedCells(context: Long): Int = cells[context].orEmpty().values.flatten().toSet().size

    fun length(context: Long, seqId: Int): Int = cells[context]?.get(seqId).orEmpty().size

    fun resize(context: Long, seqId: Int, length: Int) {
        val sequences = cells.getOrPut(context) { HashMap() }
        val held = sequences[seqId].orEmpty()
        sequences[seqId] = held.take(length) + List(maxOf(0, length - held.size)) { nextCell++ }
    }

    fun clear(context: Long) {
        cells.remove(context)
    }

    fun copy(context: Long, from: Int, to: Int) {
        copies.add(from to to)
        val sequences = cells.getOrPut(context) { HashMap() }
        sequences[to] = sequences[from].orEmpty()
    }

    /** Checks and logs a `decodeBatch` that has produced no outputs yet. */
    fun record(context: Long, batch: RawSequenceBatch, maxSequences: Int) {
        check(batch.sequences.all { it in 0 until maxSequences }) { "sequence out of range" }
        batches.add(batch.tokens.indices.map { Triple(batch.sequences[it], batch.tokens[it], batch.outputs[it] != 0) })
        outputs[context] = 0
    }

    fun addSampler(sampler: Long) {
        samplerNumber[sampler] = samplerNumber.size
    }

    /** Checks and logs a sample from [output]; returns the number of [sampler]. */
    fun sampled(sampler: Long, context: Long, output: Int): Int {
        val number = samplerNumber.getValue(sampler)
        if (output != LAST_OUTPUT) {
            check(output in 0 until (outputs[context] ?: 0)) { "output $output of ${outputs[context]}" }
            samples.add(number to output)
        }
        return number
    }
}
