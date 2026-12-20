package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.NativeFailureException
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlinx.coroutines.test.runTest

/**
 * The Whisper Studio's engine choice (#402, #506): transcribe.cpp GGUFs (Moonshine, FastConformer) open
 * `TranscribeEngine`, everything else Whisper; a FastConformer model first installs its add-on.
 */
class SpeechTranscriberFactoryTest {
    private val opened = mutableListOf<String>()
    private var installs = 0

    private fun recording(engine: String) = TranscriberFactory { path, config, vad, chunk ->
        opened += "$engine:$path:${vad ?: "-"}:${chunk ?: "-"}"
        FakeTranscriber(path, config)
    }

    private val factory = SpeechTranscriberFactory(
        whisper = recording("whisper"),
        transcribe = recording("transcribe"),
        installFastConformer = {
            installs++
            opened += "install"
        },
    )

    @Test
    fun theModelFileChoosesTheEngine() = runTest {
        factory.open("/m/ggml-tiny.en.bin", BackendConfig.CPU, "/m/vad.bin", null).close()
        factory.open("/m/moonshine-streaming-tiny-Q8_0.gguf", BackendConfig.CPU, null, null).close()
        factory.open("/m/MOONSHINE-streaming-small-F16.GGUF", BackendConfig.CPU, null, null).close()
        factory.open("/m/whisper-moonshine.bin", BackendConfig.CPU, null, null).close()
        assertEquals(
            listOf(
                "whisper:/m/ggml-tiny.en.bin:/m/vad.bin:-",
                "transcribe:/m/moonshine-streaming-tiny-Q8_0.gguf:-:-",
                "transcribe:/m/MOONSHINE-streaming-small-F16.GGUF:-:-",
                "whisper:/m/whisper-moonshine.bin:-:-",
            ),
            opened,
        )
        assertEquals(0, installs, "Moonshine and Whisper need no add-on")
    }

    @Test
    fun fastConformerModelsInstallTheAddOnFirstAndKeepTheirChunkSize() = runTest {
        factory.open("/m/nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf", BackendConfig.CPU, null, 320).close()
        factory.open("/m/Parakeet-TDT-0.6B-v3-Q4_K_M.GGUF", BackendConfig.CPU, "/m/vad.bin", null).close()
        assertEquals(
            listOf(
                "install",
                "transcribe:/m/nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf:-:320",
                "install",
                "transcribe:/m/Parakeet-TDT-0.6B-v3-Q4_K_M.GGUF:/m/vad.bin:-",
            ),
            opened,
        )
    }

    @Test
    fun anAddOnThatFailsToInstallFailsTheLoadWithoutOpeningTheModel() = runTest {
        val failing = SpeechTranscriberFactory(
            whisper = recording("whisper"),
            transcribe = recording("transcribe"),
            installFastConformer = { throw NativeFailureException(message = "Failed to load the Kggml FastConformer native library") },
        )
        assertFailsWith<NativeFailureException> {
            failing.open("/m/parakeet-tdt-0.6b-v3-Q4_K_M.gguf", BackendConfig.CPU, null, null)
        }
        assertEquals(emptyList(), opened)
        failing.open("/m/moonshine-streaming-tiny-Q8_0.gguf", BackendConfig.CPU, null, null).close()
        assertEquals(listOf("transcribe:/m/moonshine-streaming-tiny-Q8_0.gguf:-:-"), opened, "Moonshine never installs it")
    }
}
