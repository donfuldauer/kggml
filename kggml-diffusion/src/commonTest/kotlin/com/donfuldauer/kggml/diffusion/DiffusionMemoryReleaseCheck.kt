package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.BackendConfig
import kotlin.test.assertTrue

/**
 * The load / generate / [DiffusionEngine.closeAndAwait] loop of #240 against a real diffusion model, shared by the
 * JVM and Android memory tests: after every close the process's native memory must be back within
 * [marginBytes] of what it was before the first load, and loading must have raised it by more than that (so the
 * measurement can see a model at all).
 *
 * @param modelPath a txt2img model (e.g. SD-Turbo / SD 1.5 GGUF).
 * @param nativeBytes the platform's native memory measurement (Android: allocated native heap; Linux: RSS).
 */
internal suspend fun checkNativeMemoryIsReleasedAfterCloseAndAwait(
    modelPath: String,
    nativeBytes: () -> Long,
    marginBytes: Long = DEFAULT_MARGIN_BYTES,
    iterations: Int = DEFAULT_ITERATIONS,
) {
    // One warm-up cycle: the first load initializes the ggml runtime, thread pools and allocator arenas for good.
    cycle(modelPath, nativeBytes)
    val baseline = nativeBytes()
    repeat(iterations) { iteration ->
        val loaded = cycle(modelPath, nativeBytes)
        val afterClose = nativeBytes()
        val mib = { bytes: Long -> bytes / BYTES_PER_MIB }
        println(
            "#240 iteration $iteration: baseline ${mib(baseline)} MiB, loaded ${mib(loaded)} MiB, " +
                "after closeAndAwait ${mib(afterClose)} MiB",
        )
        assertTrue(
            loaded - baseline > marginBytes,
            "iteration $iteration: loading only added ${mib(loaded - baseline)} MiB, too little to measure",
        )
        assertTrue(
            afterClose - baseline <= marginBytes,
            "iteration $iteration: ${mib(afterClose - baseline)} MiB still allocated after closeAndAwait() " +
                "(baseline ${mib(baseline)} MiB, loaded ${mib(loaded)} MiB, margin ${mib(marginBytes)} MiB)",
        )
    }
}

/** Loads the model, generates one small image, closes and waits for the release; returns the memory while loaded. */
private suspend fun cycle(modelPath: String, nativeBytes: () -> Long): Long {
    val engine = DiffusionEngine(modelPath, BackendConfig.CPU)
    try {
        val image = engine.generateImage(
            DiffusionGenerationParams(prompt = "a red apple", width = 64, height = 64, sampleSteps = 1, seed = 1),
        )
        assertTrue(image.pixels.isNotEmpty())
        return nativeBytes()
    } finally {
        engine.closeAndAwait()
    }
}

private const val BYTES_PER_MIB = 1024L * 1024L
private const val DEFAULT_MARGIN_BYTES = 128L * BYTES_PER_MIB
private const val DEFAULT_ITERATIONS = 5
