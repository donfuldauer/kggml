package com.donfuldauer.kggml.benchmarks

/** What one benchmark process measures. Paths are only used to open files and never reach the report. */
internal sealed interface BenchmarkScenario {
    /** The scenario id, echoed into the report (it also names the model there). */
    val id: String

    /** Loads `kggml-runtime` and reads its `RuntimeInfo`: the process baseline the driver subtracts from peak RSS. */
    data class Noop(override val id: String) : BenchmarkScenario

    /** `WhisperEngine.transcribe` of [audioPath], language `en`, greedy. */
    data class WhisperTranscribe(override val id: String, val modelPath: String, val audioPath: String) : BenchmarkScenario {
        internal companion object {
            const val LANGUAGE: String = "en"
        }
    }

    /**
     * `WhisperEngine.transcribeStream` of [audioPath] in [CHUNK_MS] chunks, language `en`, greedy, no partial
     * hypotheses (so every repetition decodes the same turns), with the full encoder window or, with [fitAudio],
     * `WhisperEncoderWindow.FitAudio()` (#399). The committed text is scored against [REFERENCE].
     */
    data class WhisperStream(
        override val id: String,
        val modelPath: String,
        val audioPath: String,
        val fitAudio: Boolean,
    ) : BenchmarkScenario {
        internal companion object {
            const val CHUNK_MS: Int = 20

            /** What is said in `jfk.wav` (the manifest's audio), as whisper.cpp's README transcribes it. */
            const val REFERENCE: String =
                "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."
        }
    }

    /**
     * `TranscribeEngine` (Moonshine streaming, #402) on [audioPath], language `en`: `transcribe` of the whole clip, or
     * with [stream] `transcribeStream` of it in [WhisperStream.CHUNK_MS] chunks as one native stream (no voice-activity
     * gate, no partial hypotheses). The text is scored against [WhisperStream.REFERENCE].
     */
    data class TranscribeRun(
        override val id: String,
        val modelPath: String,
        val audioPath: String,
        val stream: Boolean,
    ) : BenchmarkScenario

    /** `LlamaEngine.generate` of the [PromptBuilder] prompt, greedy, [MAX_TOKENS] tokens, full prefill each time. */
    data class LlamaGenerate(override val id: String, val modelPath: String) : BenchmarkScenario {
        internal companion object {
            const val CONTEXT_LENGTH: Int = 2048
            const val BATCH_SIZE: Int = 512
            const val MAX_TOKENS: Int = 128
            const val SEED: Long = 42

            /** A repetition generating fewer tokens makes the scenario `invalid`: the workload changed. */
            const val MIN_GENERATED_TOKENS: Int = 64
        }
    }

    /**
     * Speculative decoding (#299), report-only: the [LlamaGenerate] prompt and token budget on an engine without a
     * draft and on one with [draftPath] as `LlamaEngineOptions.draftModel` (one engine open at a time), each greedy
     * and at [SAMPLED_TEMPERATURE] (seed [LlamaGenerate.SEED]). Reports decode tokens/s of both, the speedup, the
     * draft acceptance rate and whether the greedy output with the draft equals the one without it.
     */
    data class LlamaSpeculative(override val id: String, val modelPath: String, val draftPath: String) : BenchmarkScenario {
        internal companion object {
            /** The sampled half of the workload: drafts are accepted less often than greedy. */
            const val SAMPLED_TEMPERATURE: Float = 0.8f
        }
    }

    /**
     * [TEXTS] passages of [PromptBuilder.PARAGRAPH] embedded one by one with `LlamaEngine.embed(text)` and then in
     * batches with `embed(texts)` (#417), mean pooling and the default batch limits. `invalid` when a batched vector's
     * cosine similarity to its single one is below [MIN_COSINE].
     */
    data class LlamaEmbeddings(override val id: String, val modelPath: String) : BenchmarkScenario {
        internal companion object {
            const val TEXTS: Int = 32
            const val WORDS_PER_TEXT: Int = 16
            const val MIN_COSINE: Double = 0.99

            /** The passages: consecutive runs of [WORDS_PER_TEXT] words, starting over at the paragraph's end. */
            fun texts(): List<String> {
                val words = PromptBuilder.PARAGRAPH.split(' ')
                return List(TEXTS) { text ->
                    List(WORDS_PER_TEXT) { words[(text * WORDS_PER_TEXT + it) % words.size] }.joinToString(" ")
                }
            }
        }
    }

    /**
     * [SEQUENCES] different prompts, greedy, [MAX_TOKENS] tokens each: one `LlamaEngine.generate` call after the other,
     * then all of them in one `generateBatch` call (#421), on the same engine and with full prefills. `invalid` when a
     * repetition generates fewer than [MIN_GENERATED_TOKENS] tokens for a prompt.
     */
    data class LlamaParallel(override val id: String, val modelPath: String) : BenchmarkScenario {
        internal companion object {
            const val SEQUENCES: Int = 4
            const val MAX_TOKENS: Int = 64
            const val MIN_GENERATED_TOKENS: Int = 32

            /** How many numbers each prompt asks for: more than fit in [MAX_TOKENS]. */
            private const val NUMBERS: Int = 200

            /** Prompts that do not reach the end of the answer early, and part at their first words. */
            fun prompts(): List<String> = List(SEQUENCES) { i ->
                "${i + 1}. Count from ${i * NUMBERS + 1} to ${(i + 1) * NUMBERS}, separated by spaces:"
            }
        }
    }

    /**
     * [LlamaParallel]'s prompts, one per engine, on [ENGINES] engines of one `LlamaModel` (#415), which generate at the
     * same time on a share of the CPU threads each, against one engine with all of them; and the resident memory each
     * further engine adds. `invalid` when that is
     * [MAX_WEIGHTS_SHARE] of the weights or more, as if the engine had loaded them again, or when a generation is
     * shorter than [LlamaParallel.MIN_GENERATED_TOKENS].
     */
    data class LlamaShared(override val id: String, val modelPath: String) : BenchmarkScenario {
        internal companion object {
            const val ENGINES: Int = LlamaParallel.SEQUENCES
            const val MAX_WEIGHTS_SHARE: Double = 0.5

            /** Whether engines that added [engineMb] each share weights of [weightsMb]; `true` when nothing was measured. */
            fun sharesWeights(engineMb: List<Double>, weightsMb: Double): Boolean =
                engineMb.isEmpty() || engineMb.average() < weightsMb * MAX_WEIGHTS_SHARE
        }
    }

    /** `DiffusionEngine.generateImage`, [WIDTH]x[HEIGHT], one step, CFG 1 (SDXS needs both). */
    data class DiffusionGenerate(override val id: String, val modelPath: String) : BenchmarkScenario {
        internal companion object {
            const val PROMPT: String = "a lighthouse on a cliff at sunset"
            const val WIDTH: Int = 512
            const val HEIGHT: Int = 512
            const val SAMPLE_STEPS: Int = 1
            const val CFG_SCALE: Float = 1.0f
            const val SEED: Long = 42
        }
    }

    /**
     * `DiffusionEngine.generate`, [SIZE]x[SIZE], [SAMPLE_STEPS] Euler steps: without a step cache (#423) and with every mode the
     * model supports at its default settings, on one engine.
     */
    data class DiffusionStepCache(
        override val id: String,
        val modelPath: String,
        val clipLPath: String?,
        val clipGPath: String?,
    ) : BenchmarkScenario {
        internal companion object {
            const val SIZE: Int = 256
            const val SAMPLE_STEPS: Int = 20
            const val CFG_SCALE: Float = 5.0f
        }
    }

    /**
     * `SpeechSynthesizer.speak` of [TEXT] with the model's default voice (text-to-speech, #414): two sentences, so the
     * first audio arrives before the speech is complete.
     */
    data class SpeechSynthesize(override val id: String, val modelPath: String, val projectorPath: String) : BenchmarkScenario {
        internal companion object {
            const val TEXT: String = "The quick brown fox jumps over the lazy dog near the river. It is a bright, cold day in April."
            const val SEED: Int = 42
        }
    }

    companion object {
        /** The scenario [options] describe; file options are resolved to paths with [resolve]. */
        fun from(options: BenchmarkOptions, resolve: (String) -> String = { it }): BenchmarkScenario {
            val id = options.scenarioId
            fun model() = resolve(requireNotNull(options.model) { "--${BenchmarkOptions.MODEL} is required" })
            return when (options.engine) {
                BenchmarkEngine.NOOP -> Noop(id)
                BenchmarkEngine.WHISPER -> {
                    val audio = resolve(requireNotNull(options.audio) { "--${BenchmarkOptions.AUDIO} is required" })
                    when (options.workload) {
                        WhisperWorkload.TRANSCRIBE -> WhisperTranscribe(id, model(), audio)
                        WhisperWorkload.STREAM -> WhisperStream(id, model(), audio, fitAudio = false)
                        WhisperWorkload.STREAM_FIT_AUDIO -> WhisperStream(id, model(), audio, fitAudio = true)
                    }
                }
                BenchmarkEngine.LLAMA -> llama(options, model(), resolve)
                BenchmarkEngine.DIFFUSION -> when (options.diffusionWorkload) {
                    DiffusionWorkload.GENERATE -> DiffusionGenerate(id, model())
                    DiffusionWorkload.STEP_CACHE ->
                        DiffusionStepCache(id, model(), options.clipL?.let(resolve), options.clipG?.let(resolve))
                }
                BenchmarkEngine.TRANSCRIBE -> TranscribeRun(
                    id,
                    model(),
                    resolve(requireNotNull(options.audio) { "--${BenchmarkOptions.AUDIO} is required" }),
                    stream = options.workload == WhisperWorkload.STREAM,
                )
                BenchmarkEngine.SPEECH -> SpeechSynthesize(
                    id,
                    model(),
                    resolve(requireNotNull(options.projector) { "--${BenchmarkOptions.PROJECTOR} is required" }),
                )
            }
        }

        private fun llama(options: BenchmarkOptions, model: String, resolve: (String) -> String): BenchmarkScenario {
            val id = options.scenarioId
            return when (options.llamaWorkload) {
                LlamaWorkload.GENERATE -> LlamaGenerate(id, model)
                LlamaWorkload.SPECULATIVE -> LlamaSpeculative(
                    id,
                    model,
                    resolve(requireNotNull(options.draft) { "--${BenchmarkOptions.DRAFT} is required" }),
                )
                LlamaWorkload.EMBEDDINGS -> LlamaEmbeddings(id, model)
                LlamaWorkload.PARALLEL -> LlamaParallel(id, model)
                LlamaWorkload.SHARED -> LlamaShared(id, model)
            }
        }
    }
}
