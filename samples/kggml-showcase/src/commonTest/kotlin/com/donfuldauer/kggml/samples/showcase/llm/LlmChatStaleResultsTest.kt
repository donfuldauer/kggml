package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest

/** Results of work whose input was replaced while it ran are not shown next to the new input. */
@OptIn(ExperimentalCoroutinesApi::class)
class LlmChatStaleResultsTest {
    private class Harness(scope: TestScope, imageSource: ImageSource = FakeImageSource()) {
        val tokenGate = Channel<Unit>(Channel.UNLIMITED)
        val controller = LlmChatController(
            scope = CoroutineScope(StandardTestDispatcher(scope.testScheduler) + Job()),
            factory = FakeChatModelFactory { it.tokenGate = tokenGate },
            residents = ResidentModels(1L shl 40, ManualMemoryPressureObserver()),
            ioDispatcher = StandardTestDispatcher(scope.testScheduler),
            imageSource = imageSource,
            initialModelPath = "/models/qwen.gguf",
            timeSource = scope.testScheduler.timeSource,
        )
        val state get() = controller.state.value

        init {
            controller.setProjectorPath("/models/mmproj.gguf")
            controller.attachImage(ByteArray(12), "first")
        }

        /** Lets the fake model stream one more token of its answer. */
        fun nextToken() = check(tokenGate.trySend(Unit).isSuccess)

        /** Lets the fake model stream the rest of its answer. */
        fun remainingTokens() = repeat(20) { nextToken() }
    }

    @Test
    fun answerIsDroppedWhenAnotherImageIsAttachedDuringTheAnalysis() = runTest {
        imageChangeDuringTheAnalysis { attachImage(ByteArray(99), "second") }
    }

    @Test
    fun answerIsDroppedWhenTheImageIsClearedDuringTheAnalysis() = runTest {
        imageChangeDuringTheAnalysis { clearImage() }
    }

    private fun TestScope.imageChangeDuringTheAnalysis(change: LlmChatController.() -> Unit) {
        val h = Harness(this)
        h.controller.analyzeImage()
        h.nextToken()
        advanceUntilIdle()
        assertEquals("An", h.state.visionAnswer)
        h.controller.change()
        h.remainingTokens()
        advanceUntilIdle()
        assertEquals("", h.state.visionAnswer)
        assertEquals(ChatActivity.IDLE, h.state.activity)
    }

    @Test
    fun answerIsDroppedWhenAnEarlierPickDeliversDuringTheAnalysis() = runTest {
        val picked = CompletableDeferred<ByteArray?>()
        val gallery = object : ImageSource by FakeImageSource() {
            override suspend fun pickFromGallery(): ByteArray? = picked.await()
        }
        val h = Harness(this, gallery)
        h.controller.pickFromGallery()
        advanceUntilIdle()
        h.controller.analyzeImage()
        h.nextToken()
        advanceUntilIdle()
        picked.complete(ByteArray(99))
        h.remainingTokens()
        advanceUntilIdle()
        assertEquals("Photo library", h.state.image?.source)
        assertEquals("", h.state.visionAnswer)
    }

    @Test
    fun similarityIsDroppedWhenATextIsEditedWhileEmbedding() = runTest {
        val h = Harness(this)
        h.controller.setEmbedTextA("same")
        h.controller.setEmbedTextB("same")
        h.controller.compareEmbeddings()
        h.controller.setEmbedTextA("zzz")
        advanceUntilIdle()
        assertNull(h.state.similarity)
        assertEquals(ChatActivity.IDLE, h.state.activity)
    }
}
