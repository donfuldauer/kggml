package com.donfuldauer.kggml.audio

import android.Manifest
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.rule.GrantPermissionRule
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The real `AudioRecord` on an emulator or device (`./scripts/ci/run-android-instrumented.sh`; not run in CI): opens
 * the microphone, delivers whole chunks in the reported format and releases it, so a second capture opens it again.
 */
@RunWith(AndroidJUnit4::class)
class AndroidMicrophoneDeviceTest {
    @get:Rule
    val microphone: GrantPermissionRule = GrantPermissionRule.grant(Manifest.permission.RECORD_AUDIO)

    @Test
    fun capturesChunksAndReleasesTheMicrophone() = runBlocking {
        val capture = MicrophoneCapture(MicrophoneConfig(chunkMs = 50))
        val format = capture.format()
        repeat(2) { attempt ->
            val chunks = capture.frames().take(2).toList()
            assertEquals(List(2) { format.samplesIn(50) }, chunks.map { it.size }, "attempt $attempt")
            assertTrue(chunks.all { chunk -> chunk.all { it in -1f..1f } }, "samples in [-1, 1]")
        }
    }
}
