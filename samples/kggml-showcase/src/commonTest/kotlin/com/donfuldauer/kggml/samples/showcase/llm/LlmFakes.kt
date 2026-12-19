package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.StopReason
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.llama.ChatEvent
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.llama.ChatOptions
import com.donfuldauer.kggml.llama.ChatReply
import com.donfuldauer.kggml.llama.ChatRole
import com.donfuldauer.kggml.llama.ChatTemplate
import com.donfuldauer.kggml.llama.GenerationOptions
import com.donfuldauer.kggml.llama.LlamaAudio
import com.donfuldauer.kggml.llama.LlamaImage
import com.donfuldauer.kggml.llama.ToolCall
import kotlin.math.sqrt
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/** One recorded [FakeChatModel.chat] call. */
@OptIn(ExperimentalKggmlApi::class)
class ChatCall(val messages: List<ChatMessage>, val options: GenerationOptions, val chatOptions: ChatOptions) {
    /** The encoded bytes of every image of the conversation, in order. */
    val images: List<ByteArray>
        get() = messages.flatMap { it.media }.filterIsInstance<LlamaImage.Encoded>().map { it.bytes }

    /** Every audio clip of the conversation, in order. */
    val audio: List<LlamaAudio>
        get() = messages.flatMap { it.media }.filterIsInstance<LlamaAudio>()

    /** The audio clips of the last [ChatRole.USER] message. */
    val lastUserAudio: List<LlamaAudio>
        get() = messages.last { it.role == ChatRole.USER }.media.filterIsInstance<LlamaAudio>()

    /** The text of the last [ChatRole.USER] message. */
    val lastUserText: String
        get() = messages.last { it.role == ChatRole.USER }.content
}

/**
 * Deterministic LLM. Each chat streams [reply] (by default `"Echo: <last user message>"`) as one token per
 * word. With [tokenGate] set, every token waits for an element from the channel, so a test can observe streaming
 * and cancel mid-generation. JSON-schema (grammar) generations stream [jsonReply]. [prefillDelayMs] and
 * [tokenDelayMs] advance the test scheduler's virtual clock before the first token and before each later one.
 * [chatTemplate] is the GGUF template it reports (`null`: none, the controller then falls back to ChatML). With
 * [supportsAudio] the projector takes audio clips: a reply to a message with clips describes them; without it a clip
 * is rejected like the engine does.
 */
@OptIn(ExperimentalKggmlApi::class)
class FakeChatModel(
    override val spec: ChatModelSpec,
    var reply: (List<ChatMessage>) -> String = { messages -> "Echo: " + messages.last { it.role == ChatRole.USER }.content },
    var jsonReply: String = """{"name": "Maria", "age": 34, "city": "Lisbon"}""",
    var streamError: InferenceException? = null,
    var tokenGate: Channel<Unit>? = null,
    /** Stop reason of the final [TokenEvent.Completed]; `null` ends the stream without one. */
    var stopReason: StopReason? = StopReason.END_OF_GENERATION,
    /** What [countTokens] reports; `null` = unknown. */
    var promptTokens: Int? = null,
    var prefillDelayMs: Long = 0,
    var tokenDelayMs: Long = 0,
    /** Thrown by [countTokens] when set. */
    var countTokensFailure: Throwable? = null,
    override var chatTemplate: String? = FAKE_CHAT_TEMPLATE,
    /** What the device profile filled in; `null` reports the requested configuration unchanged. */
    var profileConfig: BackendConfig? = null,
    override var backendFallbackReason: String? = null,
    override var activeDeviceName: String? = null,
    /** Thrown by [formatChat] and [chat] when set, like a template error. */
    var templateFailure: InferenceException? = null,
    /** What [chatDroppedMessages] reports after the next chat: messages a shifting engine discarded. */
    override var chatDroppedMessages: Int = 0,
    override var supportsAudio: Boolean = false,
    /** A reasoning model's thinking, streamed by [chatEvents] before the [chat] reply; `null` for none (#407). */
    var thinking: String? = null,
    /** Replies of tool calls (#408), one per chat with `ChatOptions.tools`, before the [chat] replies. */
    val toolReplies: ArrayDeque<List<ToolCall>> = ArrayDeque(),
) : ChatModel {
    val calls = mutableListOf<ChatCall>()
    val formatCalls = mutableListOf<ChatCall>()
    val scoreCalls = mutableListOf<Triple<String, String, Int>>()
    var awaitedClose = false

    /** When set, [closeAndAwait] suspends until it completes, like an engine whose native release takes a while. */
    var releaseGate: CompletableDeferred<Unit>? = null

    /** [closeAndAwait] returned: the native memory is released. */
    var released = false
        private set
    var countTokensCalls = 0
        private set
    val restored = mutableListOf<ByteArray>()
    var sessionClears = 0
        private set
    var closed = false
        private set

    override val activeBackend: ComputeBackend
        get() = if (spec.config.backend == ComputeBackend.CPU_ONLY) ComputeBackend.CPU_ONLY else ComputeBackend.GPU_METAL
    override val usesGpu: Boolean get() = activeBackend != ComputeBackend.CPU_ONLY
    override val supportsVision: Boolean get() = spec.projectorPath != null
    override val contextLength: Int = 4096
    override val description: String = "fake-llm 0.5B Q4_K_M"
    override val estimatedBytes: Long = 1000
    override val appliedConfig: BackendConfig get() = profileConfig ?: spec.config
    override val builtinTemplates: List<String> = listOf("chatml", "gemma", "llama3")

    @OptIn(ExperimentalKggmlApi::class)
    override fun chatEvents(messages: List<ChatMessage>, options: GenerationOptions, chatOptions: ChatOptions): Flow<ChatEvent> {
        if (chatOptions.tools.isNotEmpty() && toolReplies.isNotEmpty()) {
            calls += ChatCall(messages, options, chatOptions)
            val toolCalls = toolReplies.removeFirst()
            return flow {
                toolCalls.forEachIndexed { i, call -> emit(ChatEvent.ToolCallParsed(i, call)) }
                val message = ChatMessage.assistant("", toolCalls = toolCalls)
                emit(ChatEvent.Completed(ChatReply(message, StopReason.END_OF_GENERATION, toolCalls.size)))
            }
        }
        val answer = super.chatEvents(messages, options, chatOptions)
        val reasoning = thinking ?: return answer
        return flow {
            emit(ChatEvent.ReasoningDelta(reasoning))
            answer.collect { event ->
                emit(
                    if (event is ChatEvent.Completed) {
                        val message = ChatMessage.assistant(event.reply.message.content, reasoning)
                        ChatEvent.Completed(event.reply.copy(message = message))
                    } else {
                        event
                    },
                )
            }
        }
    }

    override fun chat(messages: List<ChatMessage>, options: GenerationOptions, chatOptions: ChatOptions): Flow<TokenEvent> = flow {
        val call = ChatCall(messages, options, chatOptions)
        calls += call
        templateFailure?.let {
            emit(TokenEvent.Error(it))
            return@flow
        }
        val images = call.images
        if (images.isNotEmpty() && !supportsVision) {
            emit(TokenEvent.Error(InvalidInputException("no projector")))
            return@flow
        }
        val clips = call.audio
        if (clips.isNotEmpty() && !supportsAudio) {
            emit(TokenEvent.Error(InvalidInputException("the projector takes no audio")))
            return@flow
        }
        val text = when {
            options.grammar != null -> jsonReply
            images.isNotEmpty() -> "An image of ${images.size} picture(s), ${images.first().size} bytes."
            call.lastUserAudio.isNotEmpty() -> "Heard ${call.lastUserAudio.size} clip(s)."
            else -> reply(messages)
        }
        val pieces = text.split(" ").mapIndexed { i, word -> if (i == 0) word else " $word" }
        pieces.forEachIndexed { i, piece ->
            tokenGate?.receive()
            delay(if (i == 0) prefillDelayMs else tokenDelayMs)
            emit(TokenEvent.Token(i, 100 + i, piece))
            if (i == 0) {
                streamError?.let {
                    emit(TokenEvent.Error(it))
                    return@flow
                }
            }
        }
        stopReason?.let { emit(TokenEvent.Completed(pieces.size, it)) }
    }

    override suspend fun countTokens(messages: List<ChatMessage>, chatOptions: ChatOptions): Int? {
        countTokensCalls++
        countTokensFailure?.let { throw it }
        return promptTokens
    }

    /** `[template] role: content` lines, one per message, then `assistant:` (the generation prompt). */
    override suspend fun formatChat(messages: List<ChatMessage>, chatOptions: ChatOptions): String {
        formatCalls += ChatCall(messages, GenerationOptions(), chatOptions)
        templateFailure?.let { throw it }
        val name = when (val template = chatOptions.template) {
            ChatTemplate.Model -> "model"
            is ChatTemplate.Builtin -> template.name
            is ChatTemplate.Jinja -> "jinja"
        }
        val lines = messages.map { "[$name] ${it.role.name.lowercase()}: ${it.content}" }
        return (lines + "[$name] assistant:").joinToString("\n")
    }

    /**
     * Scores every word of [text] as one token: the first word with log-probability `-0.1`, each later one `0.1` lower;
     * the top alternative is the word itself except for the last, whose top choice is `"other"`.
     */
    override suspend fun scoreText(context: String, text: String, topK: Int): TextScore {
        scoreCalls += Triple(context, text, topK)
        if (text.isBlank()) throw InvalidInputException("the text to score produced no tokens")
        val words = text.trim().split(" ")
        return TextScore(
            contextTokens = context.split(" ").count { it.isNotEmpty() } + 1,
            tokens = words.mapIndexed { i, word ->
                val logProb = -0.1f * (i + 1)
                val top = if (i == words.lastIndex) "other" else word
                val topId = if (i == words.lastIndex) OTHER_TOKEN else i
                ScoredToken(
                    i,
                    word,
                    logProb,
                    List(topK) { k ->
                        if (k ==
                            0
                        ) {
                            TokenAlternative(topId, top, logProb)
                        } else {
                            TokenAlternative(ALT_TOKEN + k, "alt$k", logProb - k)
                        }
                    },
                )
            },
        )
    }

    override suspend fun saveSession(): ByteArray = "session:${calls.size}".encodeToByteArray()

    override suspend fun restoreSession(session: ByteArray) {
        restored += session
    }

    override suspend fun clearSession() {
        sessionClears++
    }

    /** A bag-of-letters embedding: texts sharing letters are similar. */
    override suspend fun embed(text: String): FloatArray {
        val v = FloatArray(26)
        text.lowercase().forEach { c -> if (c in 'a'..'z') v[c - 'a'] += 1f }
        val norm = sqrt(v.sumOf { (it * it).toDouble() }).toFloat().takeIf { it > 0 } ?: 1f
        return FloatArray(26) { v[it] / norm }
    }

    override suspend fun closeAndAwait() {
        awaitedClose = true
        close()
        releaseGate?.await()
        released = true
    }

    override fun close() {
        closed = true
    }

    companion object {
        /** The chat template a fake model reports by default. */
        const val FAKE_CHAT_TEMPLATE: String = "{% for m in messages %}{{ m.content }}{% endfor %}"

        /** Token ids of the fake scores: word `i` is token `i`, the last word's top choice "other" and "altK". */
        const val OTHER_TOKEN: Int = 900
        const val ALT_TOKEN: Int = 1000
    }
}

/** Records every [open] and hands out [FakeChatModel]s (or throws [failure]). */
class FakeChatModelFactory(
    var failure: Throwable? = null,
    private val configure: (FakeChatModel) -> Unit = {},
) : ChatModelFactory {
    val opened = mutableListOf<FakeChatModel>()

    @OptIn(ExperimentalKggmlApi::class)
    override suspend fun open(spec: ChatModelSpec): ChatModel {
        failure?.let { throw it }
        return FakeChatModel(spec).also(configure).also { opened += it }
    }
}

/** [ImageSource] fake returning fixed bytes. */
class FakeImageSource(
    var galleryImage: ByteArray? = PNG_MAGIC + ByteArray(12),
    var cameraImage: ByteArray? = JPEG_MAGIC + ByteArray(20),
) : ImageSource {
    override val canPickFromGallery: Boolean = true
    override val canCapture: Boolean = true
    override suspend fun pickFromGallery(): ByteArray? = galleryImage
    override suspend fun capture(): ByteArray? = cameraImage

    companion object {
        val PNG_MAGIC = byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A)
        val JPEG_MAGIC = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte())
    }
}
