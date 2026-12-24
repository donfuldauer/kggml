package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.llama.LlamaAudio

/** The turns of [messages] that [model] is sent: [withoutUnansweredTurns], and [withoutEarlierAudio] when it takes no audio. */
@OptIn(ExperimentalKggmlApi::class)
internal fun turnsFor(model: ChatModel, messages: List<ChatMessage>): List<ChatMessage> =
    withoutUnansweredTurns(messages).let { if (model.supportsAudio) it else withoutEarlierAudio(it) }

/**
 * [messages] with the audio clips of every message but the last removed: clips an earlier model answered would make a
 * model without audio input reject each later turn. A turn that was only a clip becomes "(audio clip)". A clip in the
 * last message stays, so sending one to such a model still reports the error.
 */
@OptIn(ExperimentalKggmlApi::class)
internal fun withoutEarlierAudio(messages: List<ChatMessage>): List<ChatMessage> =
    messages.mapIndexed { index, message ->
        if (index == messages.lastIndex || message.media.none { it is LlamaAudio }) {
            message
        } else {
            message.copy(content = message.content.ifBlank { "(audio clip)" }, media = message.media.filterNot { it is LlamaAudio })
        }
    }
