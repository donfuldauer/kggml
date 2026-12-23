package com.donfuldauer.kggml.transcribe.fastconformer

import java.io.File
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * [FastConformer.install] in a JVM whose only pointer to the engine's directory is `KGGML_TRANSCRIBE_NATIVE_PATH`: the add-on is
 * loaded from there, like the engine. Runs in a child process, since the environment of this one cannot be changed.
 */
class FastConformerEnvironmentLookupTest {
    @Test
    fun installFindsTheAddOnThroughTheEnginesEnvironmentVariable() {
        val engineDir = System.getProperty("kggml.transcribe.native.path")
        if (System.getProperty("kggml.test.requireNative").toBoolean()) {
            assertTrue(engineDir != null, "-Pkggml.requireNative=true but the transcribe host build was not found")
        }
        assumeTrue(engineDir != null, "native transcribe host build not found; run kggml-transcribe/native/scripts/build-host.sh")

        val output = File.createTempFile("kggml-addon-env-", ".log")
        try {
            val process = ProcessBuilder(
                File(System.getProperty("java.home"), "bin/java").path,
                "-Dkggml.native.path=${System.getProperty("kggml.native.path")}",
                "-cp",
                System.getProperty("java.class.path"),
                InstallFastConformerMain::class.java.name,
            ).redirectErrorStream(true).redirectOutput(output)
            process.environment()["KGGML_TRANSCRIBE_NATIVE_PATH"] = engineDir
            val child = process.start()
            val finished = child.waitFor(60, TimeUnit.SECONDS)
            if (!finished) child.destroyForcibly().waitFor()
            assertTrue(finished, "timed out: ${output.readText()}")
            assertEquals(0, child.exitValue(), output.readText())
        } finally {
            output.delete()
        }
    }
}

/** Entry point of the child process of [FastConformerEnvironmentLookupTest]: a failed install ends it with a non-zero exit code. */
internal object InstallFastConformerMain {
    @JvmStatic
    fun main(args: Array<String>) {
        FastConformer.install()
    }
}
