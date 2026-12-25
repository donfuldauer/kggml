package com.donfuldauer.kggml.docs

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.TokenEvent
import com.donfuldauer.kggml.llama.ChatEvent
import com.donfuldauer.kggml.llama.ChatMessage
import com.donfuldauer.kggml.llama.ChatOptions
import com.donfuldauer.kggml.llama.ChatReasoning
import com.donfuldauer.kggml.llama.ChatReply
import com.donfuldauer.kggml.llama.ChatTool
import com.donfuldauer.kggml.llama.ContextShift
import com.donfuldauer.kggml.llama.GenerationOptions
import com.donfuldauer.kggml.llama.KvCacheConfig
import com.donfuldauer.kggml.llama.KvCacheType
import com.donfuldauer.kggml.llama.LlamaAudio
import com.donfuldauer.kggml.llama.LlamaContextConfig
import com.donfuldauer.kggml.llama.LlamaDraftModel
import com.donfuldauer.kggml.llama.LlamaEngine
import com.donfuldauer.kggml.llama.LlamaEngineOptions
import com.donfuldauer.kggml.llama.LlamaGrammar
import com.donfuldauer.kggml.llama.LlamaImage
import com.donfuldauer.kggml.llama.LlamaVideo
import com.donfuldauer.kggml.llama.agent.LlamaAgent
import com.donfuldauer.kggml.llama.multimodal.LlamaMultimodal
import com.donfuldauer.kggml.llama.multimodal.SpeechOptions
import com.donfuldauer.kggml.llama.multimodal.SpeechSynthesizer
import com.donfuldauer.kggml.models.GgmlType
import com.donfuldauer.kggml.models.LlmRamEstimateOptions
import com.donfuldauer.kggml.models.ModelHeaderInfo
import com.donfuldauer.kggml.models.ModelInspector
import com.donfuldauer.kggml.models.estimateLlmPeakRam
import com.donfuldauer.kggml.whisper.WhisperEngine

// README.md snippets for :kggml-llama. Compiled by :docs-snippets; see build.gradle.kts.

internal suspend fun llamaGenerate(modelPath: String) {
    // snippet:start llama-generate
    val engine = LlamaEngine(
        modelPath = modelPath, // any llama.cpp GGUF, e.g. a 1–3 B Q4_K_M instruct model
        backendConfig = BackendConfig(backend = ComputeBackend.AUTO, gpuLayers = BackendConfig.ALL_GPU_LAYERS),
        contextConfig = LlamaContextConfig(contextLength = 4096),
    )
    engine.generate("Write a haiku about the sea.", GenerationOptions(maxTokens = 64)).collect { event ->
        when (event) {
            is TokenEvent.Token -> print(event.text)
            is TokenEvent.Completed -> println("\n[${event.stopReason}]")
            is TokenEvent.Error -> throw event.exception
        }
    }

    // Structured output: decoding is constrained by a grammar generated from a JSON Schema.
    val schema = """{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"""
    val json = engine.generateText(
        "Which city is the Eiffel Tower in? Answer in JSON.",
        GenerationOptions(maxTokens = 32, grammar = LlamaGrammar.jsonSchema(schema)),
    ).text

    val vector: FloatArray = engine.embed("on-device inference") // L2-normalized by default
    engine.close()
    // snippet:end llama-generate
    println("$json ${vector.size}")
}

internal suspend fun llamaEmbedBatch(modelPath: String, documents: List<String>) {
    // snippet:start llama-embed-batch
    // Batched embeddings are experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun index(passages: List<String>): List<FloatArray> = LlamaEngine(
        modelPath = modelPath, // an embedding GGUF; its own pooling is used unless embeddingPooling says otherwise
        // One batch holds up to 2048 tokens and 64 passages; a single passage may use all 2048.
        contextConfig = LlamaContextConfig(embeddingContextLength = 2048, embeddingMaxSequences = 64),
    ).use { engine -> engine.embed(passages) } // one L2-normalized vector per passage, in order
    // snippet:end llama-embed-batch
    println(index(documents).size)
}

internal suspend fun llamaRerank(modelPath: String, question: String, documents: List<String>) {
    // snippet:start llama-rerank
    // Reranking is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun best(query: String, passages: List<String>): List<String> = LlamaEngine(
        modelPath = modelPath, // a reranker GGUF, e.g. bge-reranker-v2-m3
        // The query and one passage must fit in this many tokens together.
        contextConfig = LlamaContextConfig(embeddingContextLength = 2048),
    ).use { engine -> engine.rerank(query, passages, topN = 3).map { passages[it.index] } } // most relevant first
    // snippet:end llama-rerank
    println(best(question, documents).size)
}

internal suspend fun llamaGenerateBatch(modelPath: String, prompt: String) {
    // snippet:start llama-generate-batch
    // Parallel sequences are experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun drafts(question: String): List<String> = LlamaEngine(
        modelPath = modelPath,
        // Up to 4 sequences, which share the 8192 tokens of context.
        contextConfig = LlamaContextConfig(contextLength = 8192, maxSequences = 4),
    ).use { engine ->
        // Different prompts, streamed: each event names the prompt it belongs to.
        engine.generateBatch(listOf("Summarize: $question", "Translate to French: $question")).collect { (sequence, event) ->
            if (event is TokenEvent.Token) println("$sequence: ${event.text}")
        }
        // Several answers to one prompt, which is evaluated only once.
        engine.generateTextContinuations(question, count = 4).map { it.text }
    }
    // snippet:end llama-generate-batch
    println(drafts(prompt).size)
}

internal suspend fun llamaVision(modelPath: String, projectorPath: String, jpeg: ByteArray) {
    // snippet:start llama-vision
    // Vision input is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun describe(photo: ByteArray): String {
        LlamaMultimodal.install() // images need the kggml-llama-multimodal add-on, registered once per process
        return LlamaEngine(
            modelPath = modelPath, // a vision-language GGUF, e.g. Qwen2.5-VL or Gemma 3
            options = LlamaEngineOptions(projectorPath = projectorPath), // its mmproj-*.gguf
        ).use { engine ->
            // One LlamaEngine.MEDIA_MARKER per image marks where it goes; the image stays in memory.
            val prompt = "${LlamaEngine.MEDIA_MARKER}\nDescribe this photo in one sentence."
            engine.generateText(prompt, listOf(LlamaImage.Encoded(photo)), GenerationOptions(maxTokens = 64)).text
        }
    }
    // snippet:end llama-vision
    println(describe(jpeg))
}

internal suspend fun llamaAudio(modelPath: String, projectorPath: String, pcm: ShortArray) {
    // snippet:start llama-audio
    // Audio input is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun summarize(samples: ShortArray): String {
        LlamaMultimodal.install() // audio needs the kggml-llama-multimodal add-on, registered once per process
        return LlamaEngine(
            modelPath = modelPath, // an audio-language GGUF, e.g. Qwen2.5-Omni or Ultravox
            contextConfig = LlamaContextConfig(contextLength = 4096), // every started 30 s of audio adds its tokens
            options = LlamaEngineOptions(projectorPath = projectorPath), // its mmproj-*.gguf with an audio encoder
        ).use { engine ->
            check(engine.supportsAudio) { "this projector has no audio input" }
            // 44.1 kHz stereo 16-bit PCM, e.g. from a recorder: converted to mono at engine.audioSampleRate in memory.
            val clip = LlamaAudio.Pcm16(samples, sampleRate = 44_100, channels = 2)
            engine.generateText("Summarize this recording.", listOf(clip), GenerationOptions(maxTokens = 128)).text
        }
    }
    // snippet:end llama-audio
    println(summarize(pcm))
}

@OptIn(ExperimentalKggmlApi::class) // LlamaImage.Rgb in the signature
internal suspend fun llamaVideo(modelPath: String, projectorPath: String, decoded: List<LlamaImage.Rgb>) {
    // snippet:start llama-video
    // Video input is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun narrate(frames: List<LlamaImage.Rgb>): String {
        LlamaMultimodal.install() // video needs the kggml-llama-multimodal add-on, registered once per process
        return LlamaEngine(
            modelPath = modelPath, // a vision-language GGUF trained on video, e.g. Qwen3-VL
            contextConfig = LlamaContextConfig(contextLength = 8192), // every pair of frames costs an image's tokens
            options = LlamaEngineOptions(projectorPath = projectorPath), // its mmproj-*.gguf
        ).use { engine ->
            // RGB frames from the platform's video decoder, scaled down, 2 per second of video.
            val video = LlamaVideo.Frames(frames, fps = 2f)
            engine.generateText("What happens in this video?", listOf(video), GenerationOptions(maxTokens = 128)).text
        }
    }
    // snippet:end llama-video
    println(narrate(decoded))
}

internal suspend fun llamaSpeech(modelPath: String, projectorPath: String) {
    // snippet:start llama-speech
    // Text-to-speech is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun speak(text: String, play: suspend (samples: FloatArray, sampleRate: Int) -> Unit) {
        // Kokoro-82M-F32.gguf and its mmproj-Kokoro-82M-F16.gguf; no LlamaEngine and no install() needed
        SpeechSynthesizer(modelPath, projectorPath).use { speech ->
            // Mono PCM, sentence by sentence; cancelling the collector stops the model.
            speech.speak(text, SpeechOptions(voice = "af_heart")).collect { chunk -> play(chunk, speech.sampleRate) }
        }
    }
    // snippet:end llama-speech
    speak("Hello from Kggml.") { samples, sampleRate -> println("${samples.size} samples at $sampleRate Hz") }
}

internal suspend fun inferenceTimings(llamaEngine: LlamaEngine, whisperEngine: WhisperEngine, audio: FloatArray) {
    // snippet:start inference-timings
    // Timing statistics are experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun logSpeed(llama: LlamaEngine, whisper: WhisperEngine, pcm: FloatArray) {
        val generation = llama.generateText("Write a haiku about the sea.").timings ?: return
        println("prompt ${generation.promptTokensPerSecond} tok/s, generation ${generation.generationTokensPerSecond} tok/s")
        println("first token after ${generation.timeToFirstTokenMs} ms; model loaded in ${llama.loadMs} ms")
        val transcription = whisper.transcribe(pcm).timings ?: return
        println("real-time factor ${transcription.realTimeFactor}, encoder ${transcription.encodeMs} ms")
    }
    // snippet:end inference-timings
    logSpeed(llamaEngine, whisperEngine, audio)
}

internal suspend fun llamaChat(modelPath: String, projectorPath: String, jpeg: ByteArray) {
    // snippet:start llama-chat
    // The chat API is experimental (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun chat(photo: ByteArray) {
        LlamaMultimodal.install() // images need the kggml-llama-multimodal add-on, registered once per process
        LlamaEngine(
            modelPath = modelPath, // an instruct GGUF: its chat template formats the conversation
            options = LlamaEngineOptions(projectorPath = projectorPath), // its mmproj-*.gguf, only for the image turn
        ).use { engine ->
            // The app keeps the conversation and passes all of it on every turn.
            val messages = mutableListOf(
                ChatMessage.system("You are a concise assistant."),
                ChatMessage.user("Name three uses of a paperclip."),
            )
            val reply = StringBuilder()
            engine.chat(messages, GenerationOptions(maxTokens = 128)).collect { event ->
                when (event) {
                    is TokenEvent.Token -> {
                        print(event.text)
                        reply.append(event.text)
                    }
                    is TokenEvent.Completed -> println() // at the model's end-of-turn token, which is not emitted
                    is TokenEvent.Error -> throw event.exception
                }
            }

            // Follow-up turn: the engine reuses the KV cache's matching token prefix, so normally only the new turn is
            // evaluated (a template that re-renders earlier turns differently re-evaluates from the first mismatch).
            messages += ChatMessage.assistant(reply.toString())
            messages += ChatMessage.user("Which one is the most surprising?")
            println(engine.chatText(messages, GenerationOptions(maxTokens = 128)).text)

            // A vision model takes in-memory images on a user message.
            val question = ChatMessage.user("What is in this photo?", media = listOf(LlamaImage.Encoded(photo)))
            println(engine.chatText(listOf(question), GenerationOptions(maxTokens = 64)).text)
        }
    }
    // snippet:end llama-chat
    chat(jpeg)
}

internal suspend fun llamaReasoning(modelPath: String) {
    // snippet:start llama-reasoning
    // Reasoning and prefill are experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun think(engine: LlamaEngine) {
        LlamaAgent.install() // reasoning needs the kggml-llama-agent add-on, registered once per process
        val messages = mutableListOf(ChatMessage.user("Is 391 a prime number?"))
        var reply: ChatReply? = null
        engine.chatEvents(messages, GenerationOptions(maxTokens = 1024)).collect { event ->
            when (event) {
                is ChatEvent.ReasoningDelta -> print(event.text) // the chain of thought, e.g. for a "Thinking" pane
                is ChatEvent.ContentDelta -> print(event.text) // the answer
                is ChatEvent.ToolCallParsed -> Unit // only with ChatOptions.tools (below)
                is ChatEvent.Completed -> reply = event.reply
                is ChatEvent.Error -> throw event.exception
            }
        }
        // The reply's message keeps reasoning and answer apart; the template renders the reasoning of earlier turns
        // (as reasoning_content) the way the model expects, often by dropping it.
        messages += checkNotNull(reply).message

        // Prefill: a final assistant message is continued, not answered. HIDE drops the reasoning from the events.
        messages += ChatMessage.user("Answer in JSON.")
        messages += ChatMessage.assistant("{\"prime\": ")
        val json = engine.chatReply(messages, GenerationOptions(maxTokens = 16), ChatOptions(reasoning = ChatReasoning.HIDE))
        println(json.message.content) // the whole message, "{\"prime\": " included
    }
    // snippet:end llama-reasoning
    LlamaEngine(modelPath).use { think(it) }
}

internal suspend fun llamaTools(modelPath: String) {
    // snippet:start llama-tools
    // Tool calling is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun umbrella(engine: LlamaEngine): String {
        LlamaAgent.install() // tool calls are parsed by the kggml-llama-agent add-on
        val weather = ChatTool(
            name = "get_weather",
            description = "The current weather in a city",
            parametersJsonSchema = """{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}""",
        )
        val options = ChatOptions(tools = listOf(weather)) // ToolChoice.Auto: the model answers or calls
        val messages = mutableListOf(ChatMessage.user("Do I need an umbrella in Paris today?"))
        repeat(4) {
            val reply = engine.chatReply(messages, GenerationOptions(maxTokens = 512), options)
            messages += reply.message
            if (reply.message.toolCalls.isEmpty()) return reply.message.content
            // Run each call (argumentsJson is the JSON object the model wrote) and hand its result back.
            for (call in reply.message.toolCalls) {
                val result = if (call.name == weather.name) """{"forecast": "rain", "celsius": 14}""" else "unknown tool"
                messages += ChatMessage.tool(call.id, result)
            }
        }
        error("no answer after four rounds of tool calls")
    }
    // snippet:end llama-tools
    LlamaEngine(modelPath).use { println(umbrella(it)) }
}

internal object LlamaContextShiftSnippet {
    // snippet:start llama-context-shift
    // Context shifting is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun longChat(engine: LlamaEngine, messages: MutableList<ChatMessage>) {
        // When the context fills, the oldest whole exchanges are preferably discarded (never the system messages or
        // the current request; when no older exchange can go, or the shortened rendering does not match the cache,
        // the start of the reply goes) and the reply continues. Longer conversations are trimmed by exchanges first.
        val chatOptions = ChatOptions(contextShift = ContextShift.DEFAULT)
        val reply = engine.chatText(messages, GenerationOptions(maxTokens = 512), chatOptions)
        messages += ChatMessage.assistant(reply.text)
        // Keep passing the full history: the engine skips the messages it discarded and reuses the KV cache.
        if (engine.chatDroppedMessages > 0) println("${engine.chatDroppedMessages} earlier messages are no longer in context")
    }
    // snippet:end llama-context-shift
}

internal object LlamaSpeculativeSnippet {
    // snippet:start llama-speculative
    // Speculative decoding is experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun fastReply(modelPath: String, draftPath: String, prompt: String): String =
        // A small model with the same tokenizer (e.g. Qwen2.5-0.5B-Instruct for Qwen2.5-7B-Instruct) drafts tokens that
        // the model checks in one batched decode: the reply is the model's own, only faster when drafts are accepted.
        LlamaEngine(modelPath, options = LlamaEngineOptions(draftModel = LlamaDraftModel(draftPath))).use { engine ->
            val reply = engine.generateText(prompt, GenerationOptions.GREEDY.copy(maxTokens = 256)).text
            println("acceptance rate ${engine.speculativeStats?.acceptanceRate}")
            reply
        }
    // snippet:end llama-speculative
}

internal object LlamaKvCacheSnippet {
    // snippet:start llama-kv-cache
    // KV cache types are experimental API (README, "Versioning and API stability").
    @OptIn(ExperimentalKggmlApi::class)
    suspend fun longContextEngine(modelPath: String): LlamaEngine {
        // Keys and values in 8-bit blocks: about half the cache memory of F16, so twice the context fits.
        val kvCache = KvCacheConfig(KvCacheType.Q8_0)
        // Estimate first: the model manager sizes the cache with the same types (GgmlType ids match ggmlTypeId).
        val header = (ModelInspector.inspectFile(modelPath) as ModelHeaderInfo.Gguf).header
        val keyType = GgmlType.entries.first { it.id == kvCache.keyType.ggmlTypeId }
        val valueType = GgmlType.entries.first { it.id == kvCache.valueType.ggmlTypeId }
        val estimate = estimateLlmPeakRam(header, LlmRamEstimateOptions(contextLength = 8192), keyType, valueType)
        println("KV cache ${estimate.kvCacheBytes shr 20} MiB, ~${estimate.totalBytes shr 20} MiB peak")
        // A quantized value cache needs flash attention: leave useFlashAttention on automatic (null) or true.
        return LlamaEngine(modelPath, kvCache, contextConfig = LlamaContextConfig(contextLength = 8192))
    }
    // snippet:end llama-kv-cache
}
