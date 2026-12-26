package com.donfuldauer.kggml.benchmarks

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.LlamaEngine
import com.donfuldauer.kggml.llama.LlamaModel
import com.donfuldauer.kggml.llama.LlamaModelOptions
import kotlin.time.DurationUnit
import kotlin.time.TimeSource
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.serialization.json.JsonPrimitive

/**
 * The shared-model workload (#415): engines of one `LlamaModel` at the same time, against one with all the threads, and
 * the memory each engine adds ([residentMb], `null` where it cannot be read).
 */
internal class SharedModelBenchmark(
    private val options: BenchmarkOptions,
    private val timeSource: TimeSource,
    private val residentMb: () -> Double?,
) {
    @OptIn(ExperimentalKggmlApi::class) // LlamaModel (#415)
    suspend fun run(scenario: BenchmarkScenario.LlamaShared): BenchmarkRunner.Measurement {
        val generation = llamaGeneration(temperature = 0f).copy(maxTokens = BenchmarkScenario.LlamaParallel.MAX_TOKENS)
        val prompts = BenchmarkScenario.LlamaParallel.prompts()
        val loads = mutableListOf<Double>()
        repeat(options.loadRepetitions - 1) {
            val model = LlamaModel(scenario.modelPath, options.backendConfig, LlamaModelOptions(allowBackendFallback = false))
            loads += model.loadMs
            model.closeAndAwait()
        }
        val model = LlamaModel(scenario.modelPath, options.backendConfig, LlamaModelOptions(allowBackendFallback = false))
        loads += model.loadMs
        val engines = mutableListOf<LlamaEngine>()
        try {
            var fewestTokens = Int.MAX_VALUE

            /** Tokens per second of [engines] together, each on its own prompt. */
            suspend fun tokensPerSecond(engines: List<LlamaEngine>): List<Double> = List(options.warmup + options.repetitions) {
                val mark = timeSource.markNow()
                val results = coroutineScope {
                    engines.mapIndexed { i, engine -> async { engine.generateText(prompts[i], generation) } }.awaitAll()
                }
                fewestTokens = minOf(fewestTokens, results.minOf { result -> result.tokens.size })
                results.sumOf { result -> result.tokens.size } / mark.elapsedNow().toDouble(DurationUnit.SECONDS)
            }.drop(options.warmup)

            // An engine's memory is resident once it has generated: measured after each engine's first generation.
            // The engines share the threads one would use: ggml's CPU threads spin, so more of them than cores stall.
            val threads = maxOf(1, BenchmarkRunner.resolvedThreads(options.backendConfig) / prompts.size)
            val resident = prompts.map { prompt ->
                val engine = model.newEngine(llamaContextConfig(), cpuThreads = threads)
                engines += engine
                val _ = engine.generateText(prompt, generation) // only for the memory it touches
                residentMb()
            }
            val engineMb = resident.zipWithNext { before, after -> if (before != null && after != null) after - before else null }
                .filterNotNull()
            val concurrent = tokensPerSecond(engines)
            val single = model.newEngine(llamaContextConfig())
            val alone = single.closing { tokensPerSecond(listOf(single)) }
            val weightsMb = model.modelInfo.sizeBytes / BYTES_PER_MIB
            return BenchmarkRunner.Measurement(
                backend = engines[0].backendSection(options.backend).copy(threads = BenchmarkRunner.resolvedThreads(options.backendConfig)),
                metrics = mapOf(
                    BenchmarkRunner.LOAD_MS to loads,
                    "aloneTokensPerSecond" to alone,
                    "concurrentTokensPerSecond" to concurrent,
                    "engineRssMb" to engineMb,
                ),
                details = buildMap {
                    put("engines", JsonPrimitive(engines.size))
                    put("threadsPerEngine", JsonPrimitive(threads))
                    put("weightsMb", JsonPrimitive(weightsMb))
                    // Only where every engine was measured: an unchecked scenario must not read as a verified one.
                    if (engineMb.size == engines.size - 1) {
                        put("weightsShared", JsonPrimitive(BenchmarkScenario.LlamaShared.sharesWeights(engineMb, weightsMb)))
                    }
                    resident.first()?.let { put("oneEngineRssMb", JsonPrimitive(it)) }
                    resident.last()?.let { put("allEnginesRssMb", JsonPrimitive(it)) }
                },
                valid = fewestTokens >= BenchmarkScenario.LlamaParallel.MIN_GENERATED_TOKENS &&
                    BenchmarkScenario.LlamaShared.sharesWeights(engineMb, weightsMb),
            )
        } finally {
            engines.forEach { it.close() }
            model.closeAndAwait()
        }
    }

    private companion object {
        const val BYTES_PER_MIB = 1024.0 * 1024.0
    }
}
