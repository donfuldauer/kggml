package com.donfuldauer.kggml.diffusion

import java.io.File
import kotlin.test.Test
import kotlin.time.Duration.Companion.minutes
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * #240 on the JVM: a real diffusion model's native memory is released by the time [DiffusionEngine.closeAndAwait]
 * returns, measured as the process's resident set size (Linux `/proc/self/status`).
 *
 * No model small enough to commit exists, so it runs only when `KGGML_TEST_DIFFUSION_MODEL` names a txt2img GGUF
 * (e.g. SD 1.5 Q4_0) and the diffusion host build is present; otherwise it is skipped, also under
 * `-Pkggml.requireNative=true`.
 */
class JvmDiffusionMemoryTest {
    @Test
    fun nativeMemoryIsReleasedAfterCloseAndAwait() = runTest(timeout = 30.minutes) {
        val model = System.getenv("KGGML_TEST_DIFFUSION_MODEL")?.takeIf { File(it).isFile }
        assumeTrue(model != null, "KGGML_TEST_DIFFUSION_MODEL is not set to a model file")
        assumeTrue(System.getProperty("kggml.diffusion.native.path") != null, "native diffusion host build not found")
        val status = File("/proc/self/status")
        assumeTrue(status.isFile, "resident set size is only measured on Linux")
        withContext(Dispatchers.Default) {
            checkNativeMemoryIsReleasedAfterCloseAndAwait(model!!, nativeBytes = { residentBytes(status) })
        }
    }

    private fun residentBytes(status: File): Long {
        val line = status.readLines().first { it.startsWith("VmRSS:") }
        return line.removePrefix("VmRSS:").trim().removeSuffix("kB").trim().toLong() * KIB
    }

    private companion object {
        const val KIB = 1024L
    }
}
