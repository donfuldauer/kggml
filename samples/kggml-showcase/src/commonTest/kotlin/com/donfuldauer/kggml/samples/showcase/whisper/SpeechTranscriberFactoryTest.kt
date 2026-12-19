package com.donfuldauer.kggml.samples.showcase.whisper

import com.donfuldauer.kggml.core.BackendConfig
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.coroutines.test.runTest

/** The Whisper Studio's engine choice (#402): Moonshine GGUFs open `TranscribeEngine`, everything else Whisper. */
class SpeechTranscriberFactoryTest {
    private val opened = mutableListOf<String>()

    private fun recording(engine: String) = TranscriberFactory { path, config, vad ->
        opened += "$engine:$path:${vad ?: "-"}"
        FakeTranscriber(path, config)
    }

    private val factory = SpeechTranscriberFactory(whisper = recording("whisper"), moonshine = recording("moonshine"))

    @Test
    fun theModelFileChoosesTheEngine() = runTest {
        factory.open("/m/ggml-tiny.en.bin", BackendConfig.CPU, "/m/vad.bin").close()
        factory.open("/m/moonshine-streaming-tiny-Q8_0.gguf", BackendConfig.CPU, null).close()
        factory.open("/m/MOONSHINE-streaming-small-F16.GGUF", BackendConfig.CPU, null).close()
        factory.open("/m/whisper-moonshine.bin", BackendConfig.CPU, null).close()
        assertEquals(
            listOf(
                "whisper:/m/ggml-tiny.en.bin:/m/vad.bin",
                "moonshine:/m/moonshine-streaming-tiny-Q8_0.gguf:-",
                "moonshine:/m/MOONSHINE-streaming-small-F16.GGUF:-",
                "whisper:/m/whisper-moonshine.bin:-",
            ),
            opened,
        )
    }
}
