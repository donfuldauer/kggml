package com.donfuldauer.kggml.diffusion

import android.os.Debug
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlin.test.Test
import kotlin.time.Duration.Companion.minutes
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import org.junit.Assume.assumeTrue

/**
 * #240 on Android: a real diffusion model's native memory is released by the time [DiffusionEngine.closeAndAwait]
 * returns, measured with `Debug.getNativeHeapAllocatedSize()` over five load / generate / close cycles.
 *
 * No model small enough to commit exists, so it runs only when the instrumentation argument `kggml.diffusionModel`
 * names a txt2img GGUF already on the device (e.g. `adb push sd_turbo-q8_0.gguf /data/local/tmp/`, then
 * `-Pandroid.testInstrumentationRunnerArguments.kggml.diffusionModel=/data/local/tmp/sd_turbo-q8_0.gguf`); otherwise
 * it is skipped.
 */
class AndroidDiffusionMemoryTest {
    @Test
    fun nativeMemoryIsReleasedAfterCloseAndAwait() = runTest(timeout = 30.minutes) {
        val model = InstrumentationRegistry.getArguments().getString("kggml.diffusionModel")?.takeIf { File(it).isFile }
        assumeTrue("instrumentation argument kggml.diffusionModel does not name a model file", model != null)
        withContext(Dispatchers.Default) {
            checkNativeMemoryIsReleasedAfterCloseAndAwait(model!!, nativeBytes = { Debug.getNativeHeapAllocatedSize() })
        }
    }
}
