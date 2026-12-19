package com.donfuldauer.kggml.samples.showcase.llm

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.InferenceException
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.llama.ChatEvent
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.llama.ChatOptions
import com.donfuldauer.kggml.llama.ChatReply
import com.donfuldauer.kggml.llama.GenerationOptions
import com.donfuldauer.kggml.llama.KvCacheConfig
import com.donfuldauer.kggml.llama.KvCacheType
import com.donfuldauer.kggml.llama.LlamaEngine
import com.donfuldauer.kggml.llama.LlamaEngineOptions
import com.donfuldauer.kggml.llama.agent.LlamaAgent
import com.donfuldauer.kggml.llama.multimodal.LlamaMultimodal
import com.donfuldauer.kggml.models.GgmlType
import com.donfuldauer.kggml.models.ModelHeaderInfo
import com.donfuldauer.kggml.models.ModelInspector
import com.donfuldauer.kggml.models.defaultModelFileSystem
import com.donfuldauer.kggml.models.estimateLlmPeakRam
import com.donfuldauer.kggml.samples.showcase.models.ReleasableEngine
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/**
 * What to load: a GGUF model, an optional libmtmd projector, the compute configuration and the KV cache storage type
 * (keys and values, #295).
 */
@OptIn(ExperimentalKggmlApi::class)
data class ChatModelSpec(
    val modelPath: String,
    val projectorPath: String?,
    val config: BackendConfig,
    val kvCache: KvCacheType = KvCacheType.F16,
) {
    /** Resident-cache key: a different file or configuration is a different engine. */
    val key: String
        get() = "llm:$modelPath|${projectorPath.orEmpty()}|${config.backend}|gpu=${config.gpuLayers}|threads=${config.cpuThreads}" +
            (if (config.useDeviceProfile) "" else "|no-profile") + "|kv=$kvCache"
}

/** A loaded LLM used by the chat screen ([LlamaChatModel] in the app, fakes in tests). */
interface ChatModel : ReleasableEngine {
    val spec: ChatModelSpec

    /**
     * The configuration the engine runs with (`InferenceEngine.backendConfig`): [ChatModelSpec.config] with the
     * settings left on automatic filled from the device profile when [BackendConfig.useDeviceProfile] is set.
     */
    val appliedConfig: BackendConfig get() = spec.config

    /** Why [activeBackend] is not the requested backend, or `null` (`InferenceEngine.backendFallbackReason`). */
    val backendFallbackReason: String? get() = null

    /** The GPU the model runs on, or `null` on the CPU (`InferenceEngine.activeDeviceName`). */
    val activeDeviceName: String? get() = null

    /** Names of llama.cpp's builtin chat formats (`LlamaEngine.builtinChatTemplates()`). */
    val builtinTemplates: List<String> get() = listOf(ChatTemplateSettings.FALLBACK_BUILTIN_TEMPLATE)

    /** The backend the model actually runs on (never [ComputeBackend.AUTO]). */
    val activeBackend: ComputeBackend
    val usesGpu: Boolean
    val supportsVision: Boolean

    /** The projector has an audio encoder (`LlamaEngine.supportsAudio`): user messages can carry audio clips. */
    val supportsAudio: Boolean
    val contextLength: Int
    val description: String

    /** Estimated resident bytes (header-based peak RAM estimate, or the file size). */
    val estimatedBytes: Long

    /**
     * The model's own chat template (GGUF `tokenizer.chat_template`), or `null` when the GGUF has none: the controller
     * then renders with llama.cpp's builtin ChatML format.
     */
    val chatTemplate: String?

    /**
     * Streams the assistant's reply to [messages] (the whole conversation; images of a vision question and recorded
     * audio clips ride on the user message as [com.donfuldauer.kggml.llama.LlamaImage]s and
     * [com.donfuldauer.kggml.llama.LlamaAudio]s), rendered with the template [chatOptions] selects.
     */
    @OptIn(ExperimentalKggmlApi::class)
    fun chat(messages: List<ChatMessage>, options: GenerationOptions, chatOptions: ChatOptions): Flow<TokenEvent>

    /**
     * Streams the reply like [chat], with a reasoning model's chain of thought separated from its answer
     * (`LlamaEngine.chatEvents`, parsed by the kggml-llama-agent add-on). This default (test fakes) reports the whole
     * [chat] reply as the answer.
     */
    @OptIn(ExperimentalKggmlApi::class)
    fun chatEvents(messages: List<ChatMessage>, options: GenerationOptions, chatOptions: ChatOptions): Flow<ChatEvent> = flow {
        val text = StringBuilder()
        var tokens = 0
        chat(messages, options, chatOptions).collect { event ->
            when (event) {
                is TokenEvent.Token -> {
                    tokens++
                    text.append(event.text)
                    emit(ChatEvent.ContentDelta(event.text))
                }
                is TokenEvent.Completed -> {
                    val reply = ChatReply(ChatMessage.assistant(text.toString()), event.stopReason, tokens, event.timings)
                    emit(ChatEvent.Completed(reply))
                }
                is TokenEvent.Error -> emit(ChatEvent.Error(event.exception))
            }
        }
    }

    /**
     * Number of tokens the prompt [chat] renders for [messages] encodes to, for the prefill rate on the status line;
     * `null` when the model cannot tell.
     */
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun countTokens(messages: List<ChatMessage>, chatOptions: ChatOptions): Int? = null

    /** The prompt [chat] would evaluate for [messages]: the conversation rendered by the template (`formatChat`). */
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun formatChat(messages: List<ChatMessage>, chatOptions: ChatOptions): String

    /**
     * Scores [text] after [context] in one teacher-forced pass (`LlamaEngine.score`): the log-probability of each
     * token of [text] and the [topK] tokens the model found most likely in its place. Replaces the KV cache.
     */
    suspend fun scoreText(context: String, text: String, topK: Int): TextScore

    /** Messages a shifting [chat] discarded from the front of the conversation (`LlamaEngine.chatDroppedMessages`). */
    val chatDroppedMessages: Int get() = 0

    /** Serializes the KV cache + token history. */
    suspend fun saveSession(): ByteArray

    /** Replaces the KV cache with a [saveSession] blob. */
    suspend fun restoreSession(session: ByteArray)

    suspend fun clearSession()

    /** L2-normalized embedding of [text]. */
    suspend fun embed(text: String): FloatArray
}

/** Opens [ChatModel]s; may block on native model loading (called on the I/O dispatcher). */
fun interface ChatModelFactory {
    suspend fun open(spec: ChatModelSpec): ChatModel
}

/** Production [ChatModelFactory] backed by `:kggml-llama`. */
object LlamaChatModelFactory : ChatModelFactory {
    // The KV cache types are experimental API (#295). The showcase leaves flash attention on automatic, which a
    // quantized value cache needs.
    @OptIn(ExperimentalKggmlApi::class)
    override suspend fun open(spec: ChatModelSpec): ChatModel {
        val projectorPath = spec.projectorPath?.takeIf { it.isNotBlank() }
        // Image and audio prompts need the multimodal add-on (kggml-llama-multimodal), registered once before the engine loads.
        if (projectorPath != null) LlamaMultimodal.install()
        // The chat splits a reasoning model's thinking from its answer with the agent add-on (kggml-llama-agent).
        LlamaAgent.install()
        val options = LlamaEngineOptions(projectorPath = projectorPath)
        val engine = if (spec.kvCache == KvCacheType.F16) {
            LlamaEngine(modelPath = spec.modelPath, backendConfig = spec.config, options = options)
        } else {
            LlamaEngine(spec.modelPath, KvCacheConfig(spec.kvCache), spec.config, options = options)
        }
        val estimate = runCatching { estimatedPeakRam(spec) }
            .getOrElse { defaultModelFileSystem().size(spec.modelPath).coerceAtLeast(0) }
        return LlamaChatModel(engine, spec, estimate)
    }

    /** The model manager's header-based estimate; for a GGUF with the KV cache sized for [ChatModelSpec.kvCache]. */
    @OptIn(ExperimentalKggmlApi::class)
    private fun estimatedPeakRam(spec: ChatModelSpec): Long = when (val info = ModelInspector.inspectFile(spec.modelPath)) {
        is ModelHeaderInfo.Gguf -> {
            val type = GgmlType.entries.first { it.id == spec.kvCache.ggmlTypeId }
            estimateLlmPeakRam(info.header, keyCacheType = type).totalBytes
        }
        else -> info.estimatedPeakRam.totalBytes
    }
}

/** [ChatModel] over a [LlamaEngine]. */
class LlamaChatModel(
    private val engine: LlamaEngine,
    override val spec: ChatModelSpec,
    override val estimatedBytes: Long,
) : ChatModel {
    override val activeBackend: ComputeBackend get() = engine.activeBackend
    override val usesGpu: Boolean get() = engine.usesGpu
    override val appliedConfig: BackendConfig get() = engine.backendConfig

    @OptIn(ExperimentalKggmlApi::class)
    override val backendFallbackReason: String? get() = engine.backendFallbackReason
    override val activeDeviceName: String? get() = engine.activeDeviceName

    @OptIn(ExperimentalKggmlApi::class)
    override val builtinTemplates: List<String>
        get() = LlamaEngine.builtinChatTemplates().ifEmpty { listOf(ChatTemplateSettings.FALLBACK_BUILTIN_TEMPLATE) }

    @OptIn(ExperimentalKggmlApi::class)
    override val supportsVision: Boolean get() = engine.supportsVision

    @OptIn(ExperimentalKggmlApi::class)
    override val supportsAudio: Boolean get() = engine.supportsAudio
    override val contextLength: Int get() = engine.contextLength
    override val description: String get() = engine.modelInfo.description

    @OptIn(ExperimentalKggmlApi::class)
    override val chatTemplate: String? get() = engine.chatTemplate

    @OptIn(ExperimentalKggmlApi::class)
    override fun chat(messages: List<ChatMessage>, options: GenerationOptions, chatOptions: ChatOptions): Flow<TokenEvent> =
        engine.chat(messages, options, chatOptions)

    @OptIn(ExperimentalKggmlApi::class)
    override fun chatEvents(messages: List<ChatMessage>, options: GenerationOptions, chatOptions: ChatOptions): Flow<ChatEvent> =
        engine.chatEvents(messages, options, chatOptions)

    // The prompt chat evaluates, tokenized the way chat tokenizes it (BOS as the vocabulary requires, control tokens
    // parsed). With reusePromptCache a later turn only evaluates the suffix after the cached prefix, so the controller
    // asks only when the KV cache is empty (whole prompt evaluated).
    @OptIn(ExperimentalKggmlApi::class)
    override suspend fun countTokens(messages: List<ChatMessage>, chatOptions: ChatOptions): Int? = try {
        engine.tokenize(engine.formatChat(messages, chatOptions), addSpecial = true, parseSpecial = true).size
    } catch (ignored: InferenceException) {
        null // The status line then leaves the prefill out; chat reports the failure, if it persists.
    }

    @OptIn(ExperimentalKggmlApi::class)
    override suspend fun formatChat(messages: List<ChatMessage>, chatOptions: ChatOptions): String =
        engine.formatChat(messages, chatOptions)

    // The context is tokenized like a prompt (BOS as the vocabulary requires, control tokens parsed), the text as a
    // continuation of it (no BOS, control tokens as plain text). With no context token the first token of the text
    // has nothing before it to be predicted from, so scoring starts at the second.
    @OptIn(ExperimentalKggmlApi::class)
    override suspend fun scoreText(context: String, text: String, topK: Int): TextScore {
        val contextTokens = engine.tokenize(context, addSpecial = true, parseSpecial = true)
        val textTokens = engine.tokenize(text, addSpecial = false, parseSpecial = false)
        if (textTokens.isEmpty()) throw InvalidInputException("the text to score produced no tokens")
        val tokens = contextTokens + textTokens
        val firstScored = contextTokens.size.coerceAtLeast(1)
        val scores = engine.score(tokens, firstScored = firstScored, topK = topK)
        val rows = 0 until scores.rows
        val ids = (tokens.drop(firstScored) + rows.flatMap { scores.topTokens(it).asList() }).toSet()
        val pieces = ids.associateWith { engine.detokenize(intArrayOf(it), renderSpecial = true) }
        return TextScore(
            contextTokens = contextTokens.size,
            tokens = scoredTokens(
                tokens,
                firstScored,
                scores.tokenLogProbabilities,
                topTokens = scores::topTokens,
                topLogProbabilities = scores::topLogProbabilities,
                piece = { pieces.getValue(it) },
            ),
        )
    }

    @OptIn(ExperimentalKggmlApi::class)
    override val chatDroppedMessages: Int get() = engine.chatDroppedMessages

    @OptIn(ExperimentalKggmlApi::class)
    override suspend fun saveSession(): ByteArray = engine.saveSession()

    @OptIn(ExperimentalKggmlApi::class)
    override suspend fun restoreSession(session: ByteArray) = engine.restoreSession(session)

    override suspend fun clearSession() = engine.clearSession()

    override suspend fun embed(text: String): FloatArray = engine.embed(text, normalize = true)

    override suspend fun closeAndAwait() = engine.closeAndAwait()

    override fun close() = engine.close()
}
