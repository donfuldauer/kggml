package com.donfuldauer.kggml.benchmark

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import kotlin.math.ln
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class BenchmarkLogicTest {
    @Test
    fun jsonEncodesNestedValuesAndEscapes() {
        val json = Json.obj(
            "s" to "a\"b\\c\n",
            "i" to 3,
            "d" to 1.23456789,
            "nan" to Double.NaN,
            "b" to true,
            "n" to null,
            "l" to listOf(1, "x"),
            "e" to ComputeBackend.GPU_VULKAN,
        ).encode()
        assertEquals(
            """{"s":"a\"b\\c\n","i":3,"d":1.2346,"nan":null,"b":true,"n":null,"l":[1,"x"],"e":"GPU_VULKAN"}""",
            json,
        )
    }

    @Test
    fun summaryUsesInterpolatedQuantiles() {
        val s = Summary.of(listOf(4.0, 1.0, 3.0, 2.0))!!
        assertEquals(2.5, s.median)
        assertEquals(1.75, s.p25)
        assertEquals(3.25, s.p75)
        assertEquals(1.0, s.min)
        assertEquals(4.0, s.max)
        assertEquals(listOf(4.0, 1.0, 3.0, 2.0), s.samples) // raw, in measurement order
        assertNull(Summary.of(emptyList()))
    }

    @Test
    fun wordErrorRateIgnoresCaseAndPunctuation() {
        assertEquals(0.0, wordErrorRate("And so, my fellow Americans!", "and so my fellow americans"))
        assertEquals(0.2, wordErrorRate("one two three four five", "one two tree four five"))
        assertEquals(1.0, wordErrorRate("", "noise"))
    }

    @Test
    fun llamaVerdictNeedsThirtyTwoTokensForOkAndEightForDrift() {
        assertEquals(Verdict.OK, llamaVerdict(matchingPrefix = 128, referenceSize = 128, candidateSize = 128))
        assertEquals(Verdict.OK, llamaVerdict(matchingPrefix = 32, referenceSize = 128, candidateSize = 128))
        assertEquals(Verdict.DRIFT, llamaVerdict(matchingPrefix = 21, referenceSize = 128, candidateSize = 128)) // Metal vs CPU, iPhone 13
        assertEquals(Verdict.DRIFT, llamaVerdict(matchingPrefix = 8, referenceSize = 128, candidateSize = 128))
        assertEquals(Verdict.MISMATCH, llamaVerdict(matchingPrefix = 1, referenceSize = 128, candidateSize = 128)) // #311 / #312
        // A reference that ended early only needs to be matched whole.
        assertEquals(Verdict.OK, llamaVerdict(matchingPrefix = 5, referenceSize = 5, candidateSize = 5))
        assertEquals(Verdict.DRIFT, llamaVerdict(matchingPrefix = 8, referenceSize = 20, candidateSize = 20))
        assertEquals(Verdict.OK, llamaVerdict(matchingPrefix = 0, referenceSize = 0, candidateSize = 0))
        // ... but a candidate that keeps going past a short reference did not stop where the CPU did.
        assertEquals(Verdict.DRIFT, llamaVerdict(matchingPrefix = 5, referenceSize = 5, candidateSize = 128))
        assertEquals(Verdict.MISMATCH, llamaVerdict(matchingPrefix = 3, referenceSize = 5, candidateSize = 5))
    }

    @Test
    fun everyRepetitionIsChecked() {
        val reference = IntArray(40) { it }
        val check = worstLlamaCheck(reference, listOf(reference, intArrayOf(0, 1), reference))
        assertEquals(LlamaCheck(index = 1, matchingPrefix = 2, verdict = Verdict.MISMATCH), check)
        assertNull(worstLlamaCheck(reference, emptyList()))
    }

    @Test
    fun nearTieIsOneDisagreeingStepNotAMismatch() {
        // #339 / #344: Qwen2.5-0.5B, a 0.04-logit tie at greedy step 2 ("describes" vs "is"). Free-running, the GPU splits
        // there (prefix 2: MISMATCH); teacher-forced, it disagrees at that step only.
        val reference = IntArray(32) { 100 + it }
        val predicted = reference.indices.map { if (it == 2) 7 else reference[it] }
        val forced = teacherForcing(reference, predicted)
        assertEquals(TeacherForcing(steps = 32, scored = 32, agreed = 31, disagreements = listOf(2), missedEnd = false), forced)
        assertEquals(Verdict.OK, teacherForcedVerdict(forced))
        val freeRun = llamaVerdict(matchingPrefix = 2, referenceSize = 32, candidateSize = 32)
        assertEquals(Verdict.MISMATCH, freeRun)
        assertEquals(Verdict.OK, llamaRunVerdict(teacherForcedVerdict(forced), Verdict.OK, freeRun))
    }

    @Test
    fun garbageOutputIsStillAMismatch() {
        // #343: a broken kernel predicts the reference's token at almost no step.
        val reference = IntArray(32) { 100 + it }
        val predicted = reference.indices.map { if (it == 0) reference[0] else 5 }
        val forced = teacherForcing(reference, predicted)
        assertEquals(1, forced.agreed)
        assertEquals(Verdict.MISMATCH, teacherForcedVerdict(forced))
        assertEquals(Verdict.MISMATCH, llamaRunVerdict(teacherForcedVerdict(forced), Verdict.OK, Verdict.MISMATCH))
    }

    @Test
    fun teacherForcedThresholds() {
        fun verdictWith(disagreements: Int) =
            teacherForcedVerdict(teacherForcing(IntArray(10) { it }, List(10) { if (it < disagreements) -2 else it }))
        assertEquals(Verdict.OK, verdictWith(0))
        assertEquals(Verdict.OK, verdictWith(1)) // 90 %
        assertEquals(Verdict.DRIFT, verdictWith(2))
        assertEquals(Verdict.DRIFT, verdictWith(3)) // 70 %
        assertEquals(Verdict.MISMATCH, verdictWith(4))
    }

    @Test
    fun endOfGenerationIsAStepToo() {
        // The reference stopped after 3 tokens: the candidate must stop there as well.
        val expected = intArrayOf(1, 2, 3, END_OF_GENERATION)
        val keepsGoing = teacherForcing(expected, listOf(1, 2, 3, 4))
        assertEquals(listOf(3), keepsGoing.disagreements)
        assertTrue(keepsGoing.missedEnd)
        assertEquals(0.75, keepsGoing.agreement)
        assertEquals(Verdict.DRIFT, teacherForcedVerdict(keepsGoing)) // never OK, as with the free-running check
        assertEquals(Verdict.OK, teacherForcedVerdict(teacherForcing(expected, listOf(1, 2, 3, END_OF_GENERATION))))
        assertEquals(Verdict.OK, teacherForcedVerdict(teacherForcing(IntArray(0), emptyList())))
        // 10 of 11 steps agree (91 %), but the candidate kept going where the reference stopped: never OK.
        val longer = IntArray(10) { it } + END_OF_GENERATION
        val missed = teacherForcing(longer, longer.indices.map { if (it < 10) it else 99 })
        assertTrue(missed.missedEnd)
        assertEquals(Verdict.DRIFT, teacherForcedVerdict(missed))
        assertEquals(Verdict.DRIFT, llamaRunVerdict(teacherForcedVerdict(missed), Verdict.OK, Verdict.DRIFT))
        // Too few scored steps: the free-running check decides, but a scored missed end still caps it at DRIFT.
        val reference40 = IntArray(40) { it } + END_OF_GENERATION
        val fewScored = teacherForcing(reference40, reference40.indices.map { if (it >= 34) 99 else null })
        assertTrue(fewScored.missedEnd)
        assertNull(teacherForcedVerdict(fewScored))
        assertEquals(Verdict.DRIFT, llamaRunVerdict(null, Verdict.OK, Verdict.OK, fewScored.missedEnd))
        assertEquals(Verdict.OK, llamaRunVerdict(null, Verdict.OK, Verdict.OK, missedEnd = false))
        // An end step that could not be scored proves nothing: it counts as missed.
        val unscoredEnd = teacherForcing(longer, longer.indices.map { if (it < 10) it else null })
        assertTrue(unscoredEnd.missedEnd)
        assertEquals(10, unscoredEnd.scored)
        assertEquals(Verdict.DRIFT, teacherForcedVerdict(unscoredEnd))
        // A disagreement elsewhere is not a missed end.
        val earlySplit = teacherForcing(longer, longer.indices.map { if (it == 3) 99 else longer[it] })
        assertEquals(false, earlySplit.missedEnd)
        assertEquals(Verdict.OK, teacherForcedVerdict(earlySplit))
    }

    @Test
    fun unscoredStepsAreSkippedAndTooFewFallBackToTheFreeRun() {
        val reference = IntArray(32) { it }
        val mostlyUnscored = teacherForcing(reference, reference.indices.map { if (it < 7) it else null })
        assertEquals(7, mostlyUnscored.scored)
        assertNull(teacherForcedVerdict(mostlyUnscored))
        assertEquals(Verdict.DRIFT, llamaRunVerdict(null, Verdict.OK, Verdict.DRIFT))
        val someUnscored = teacherForcing(reference, reference.indices.map { if (it % 2 == 0) it else null })
        assertEquals(Verdict.OK, teacherForcedVerdict(someUnscored))
        assertNull(teacherForcing(IntArray(1), listOf(null)).agreement)
        assertFailsWith<IllegalArgumentException> { teacherForcing(reference, emptyList()) }
    }

    @Test
    fun klDivergenceOfTopTokens() {
        val p = floatArrayOf(ln(0.5f), ln(0.3f), ln(0.2f))
        assertEquals(0.0, klDivergence(p, p), 1e-9)
        // The whole distribution in the top tokens: the exact divergence.
        val q = floatArrayOf(ln(0.4f), ln(0.4f), ln(0.2f))
        assertEquals(0.5 * ln(0.5 / 0.4) + 0.3 * ln(0.3 / 0.4), klDivergence(p, q), 1e-6)
        // A partial top: the rest of the mass counts as one more outcome.
        val top = floatArrayOf(ln(0.6f))
        assertEquals(0.6 * ln(0.6 / 0.3) + 0.4 * ln(0.4 / 0.7), klDivergence(top, floatArrayOf(ln(0.3f))), 1e-6)
        // A token the candidate rules out costs a large, finite divergence; mismatched sizes are a bug.
        val ruledOut = klDivergence(floatArrayOf(0f), floatArrayOf(Float.NEGATIVE_INFINITY))
        assertTrue(ruledOut > 10 && ruledOut.isFinite())
        assertFailsWith<IllegalArgumentException> { klDivergence(p, top) }
        // NaN logits (a broken kernel) count as ruled-out tokens: large and finite, never NaN (written as null).
        val nan = klDivergence(floatArrayOf(0f), floatArrayOf(Float.NaN))
        assertTrue(nan > 10 && nan.isFinite())
        assertTrue(perplexity(listOf(0.0, Double.NaN))!!.isFinite())
    }

    @Test
    fun perplexityOfLogProbabilities() {
        assertNull(perplexity(emptyList()))
        assertEquals(4.0, perplexity(listOf(ln(0.25), ln(0.25)))!!, 1e-9)
        assertEquals(1.0, perplexity(listOf(0.0))!!, 1e-9)
        // A ruled-out token keeps the perplexity finite (a report writes an infinite one as null, "not measured").
        val ruledOut = perplexity(listOf(0.0, Double.NEGATIVE_INFINITY))!!
        assertTrue(ruledOut.isFinite() && ruledOut > 1e20)
    }

    @Test
    fun verdictInputsKeepFullPrecisionInReports() {
        // 0.02004 is above LLAMA_OK_KL; rounded to 4 decimals (0.02) the aggregator would recompute ok (#347).
        val json = Json.obj("kl" to Json.Exact(0.02004), "rounded" to 0.02004, "inf" to Json.Exact(Double.POSITIVE_INFINITY))
        assertEquals("""{"kl":0.02004,"rounded":0.02,"inf":null}""", json.encode())
    }

    @Test
    fun distributionMeasuresDecideTheTeacherForcedVerdict() {
        // #347: with KL divergence and perplexity the near-tie of #339 (one disagreeing step, tiny divergence) is OK
        // even below the old 90 % agreement, and a confident wrong token is not.
        val reference = IntArray(10) { it }
        val oneTie = teacherForcing(reference, reference.indices.map { if (it < 2) -2 else it })
        fun measured(base: TeacherForcing, kl: Double, perplexity: Double = 10.0) =
            base.copy(klDivergences = List(base.steps) { kl }, referencePerplexity = 10.0, perplexity = perplexity)
        assertEquals(Verdict.DRIFT, teacherForcedVerdict(oneTie)) // 80 % without measures
        assertEquals(Verdict.OK, teacherForcedVerdict(measured(oneTie, kl = 0.004)))
        assertEquals(
            Verdict.OK,
            teacherForcedVerdict(
                measured(
                    oneTie,
                    kl = LLAMA_OK_KL,
                    perplexity =
                    10.0 * (1 + LLAMA_OK_PERPLEXITY_CHANGE / 2),
                ),
            ),
        )
        assertEquals(Verdict.DRIFT, teacherForcedVerdict(measured(oneTie, kl = LLAMA_OK_KL * 2)))
        assertEquals(Verdict.DRIFT, teacherForcedVerdict(measured(oneTie, kl = 0.004, perplexity = 11.0)))
        assertEquals(Verdict.DRIFT, teacherForcedVerdict(measured(oneTie, kl = 0.004, perplexity = 9.0)))
        assertEquals(Verdict.MISMATCH, teacherForcedVerdict(measured(oneTie, kl = LLAMA_DRIFT_KL * 1.5)))
        assertEquals(Verdict.MISMATCH, teacherForcedVerdict(measured(oneTie, kl = 0.004, perplexity = 13.0)))
        // #343: a broken kernel is a mismatch whatever the divergence says.
        val garbage = teacherForcing(reference, reference.indices.map { if (it < 4) -2 else it })
        assertEquals(Verdict.MISMATCH, teacherForcedVerdict(measured(garbage, kl = 0.0)))
        // A missed end is never OK.
        val expected = intArrayOf(1, 2, 3, 4, 5, 6, 7, 8, END_OF_GENERATION)
        val missed = teacherForcing(expected, listOf(1, 2, 3, 4, 5, 6, 7, 8, 9))
        assertEquals(Verdict.DRIFT, teacherForcedVerdict(measured(missed, kl = 0.001)))

        val summary = measured(oneTie, kl = 0.0).copy(klDivergences = listOf(0.0, 0.3, 0.1) + List(7) { 0.0 }, perplexity = 12.0)
        assertEquals(0.04, summary.meanKlDivergence!!, 1e-12)
        assertEquals(0.3, summary.maxKlDivergence)
        assertEquals(1, summary.maxKlDivergenceStep)
        assertEquals(0.2, summary.perplexityChange!!, 1e-12)
        assertNull(oneTie.meanKlDivergence)
        assertNull(oneTie.maxKlDivergenceStep)
        assertNull(oneTie.perplexityChange)
    }

    @Test
    fun inconsistentRepetitionsFailEvenWithPerfectTeacherForcing() {
        assertEquals(Verdict.MISMATCH, llamaRunVerdict(Verdict.OK, Verdict.MISMATCH, Verdict.OK))
        assertEquals(Verdict.DRIFT, llamaRunVerdict(Verdict.OK, Verdict.DRIFT, Verdict.MISMATCH))
    }

    @Test
    fun worstVerdictWins() {
        assertEquals(Verdict.MISMATCH, worst(listOf(Verdict.OK, Verdict.MISMATCH, Verdict.DRIFT)))
        assertEquals(Verdict.OK, worst(listOf(Verdict.OK, Verdict.OK)))
        assertNull(worst(emptyList()))
    }

    @Test
    fun modelsWithoutACpuReferenceAreReported() {
        fun run(isReference: Boolean) = Json.obj("status" to "ok", "correctness" to Json.obj("isReference" to isReference))
        val report = Json.obj(
            "results" to listOf(
                Json.obj("model" to Json.obj("id" to "good"), "status" to "measured", "runs" to listOf(run(true), run(false))),
                Json.obj("model" to Json.obj("id" to "gpu-only"), "status" to "measured", "runs" to listOf(run(false))),
                Json.obj("model" to Json.obj("id" to "offline"), "status" to "download_failed"),
            ),
        )
        assertEquals(listOf("gpu-only", "offline"), Benchmark.modelsWithoutCpuReference(report))
        assertNull(EmittedReport("{}", emptyList()).problem)
        assertTrue(EmittedReport("{}", listOf("gpu-only")).problem.orEmpty().contains("gpu-only"))
    }

    @Test
    fun whisperVerdictByWordErrorRate() {
        assertEquals(Verdict.OK, whisperVerdict(0.0))
        assertEquals(Verdict.OK, whisperVerdict(0.1))
        assertEquals(Verdict.DRIFT, whisperVerdict(0.2))
        assertEquals(Verdict.MISMATCH, whisperVerdict(0.5))
    }

    @Test
    fun commonPrefix() {
        assertEquals(2, commonPrefixLength(intArrayOf(1, 2, 3), intArrayOf(1, 2, 4)))
        assertEquals(0, commonPrefixLength(intArrayOf(), intArrayOf(1)))
    }

    @Test
    fun emitterRoundTripsLargeReportsThroughNoisyLogs() {
        val json = Json.obj("text" to "ü€".repeat(2_000)).encode()
        val lines = ResultEmitter.lines("run-1", json)
        assertTrue(lines.size > 1)
        assertTrue(lines.all { it.length < 1_000 })
        val noisy = lines.reversed().map { "12-04 10:00:00.000  123  456 I KGGML_BENCH: $it" } + "unrelated"
        assertEquals(json, ResultEmitter.decode("run-1", noisy))
        assertNull(ResultEmitter.decode("run-1", noisy.drop(1)))
        assertNull(ResultEmitter.decode("other", noisy))
    }

    @Test
    fun wavParserReads16BitPcm() {
        val samples = shortArrayOf(0, 1, -1, Short.MAX_VALUE, Short.MIN_VALUE)
        val data = ByteArray(samples.size * 2).also { b ->
            samples.forEachIndexed { i, s ->
                b[2 * i] = s.toByte()
                b[2 * i + 1] = (s.toInt() shr 8).toByte()
            }
        }
        val header = wavHeader(sampleRate = 16_000, channels = 1, dataSize = data.size)
        val audio = parseWav(header + data)
        assertEquals(16_000, audio.sampleRate)
        assertEquals(1, audio.channels)
        assertTrue(samples.contentEquals(audio.samples))
        assertFailsWith<IllegalArgumentException> { parseWav(ByteArray(4)) }
    }

    @Test
    fun wavParserReadsChunkSizesAsUnsigned() {
        val data = ByteArray(8) { 1 }
        // 0xFFFFFFFF marks a streamed file of unknown length: the samples run to the end of the file.
        assertEquals(4, parseWav(wavHeader(sampleRate = 16_000, channels = 1, dataSize = -1) + data).samples.size)
        // A size above 2 GiB is clamped to the bytes present, never a negative array size.
        assertEquals(4, parseWav(wavHeader(sampleRate = 16_000, channels = 1, dataSize = 0x80000002.toInt()) + data).samples.size)
    }

    @Test
    fun wavParserRejectsMalformedChunksCleanly() {
        val header = wavHeader(sampleRate = 16_000, channels = 1, dataSize = 8)
        // An unknown chunk claiming more than 2 GiB before the data chunk: skipping it leaves the file.
        val huge = header.copyOfRange(0, 12) + "LIST".encodeToByteArray() +
            byteArrayOf(2, 0, 0, 0x80.toByte()) + header.copyOfRange(12, header.size) + ByteArray(8)
        assertFailsWith<IllegalArgumentException> { parseWav(huge) }
        // A truncated fmt chunk.
        assertFailsWith<IllegalArgumentException> { parseWav(header.copyOfRange(0, 24)) }
    }

    @Test
    fun smokeCandidatesStartWithTheCpuReference() {
        val candidates = candidateConfigs(
            BenchmarkSuite.SMOKE,
            SweepHardware(setOf(ComputeBackend.GPU_VULKAN, ComputeBackend.AUTO), recommendedThreads = 4, hardwareThreads = 8),
        )
        assertEquals(
            listOf(
                BackendConfig(backend = ComputeBackend.CPU_ONLY, gpuLayers = 0, cpuThreads = 4, useDeviceProfile = false),
                BackendConfig(backend = ComputeBackend.GPU_VULKAN, useDeviceProfile = false),
            ),
            candidates,
        )
    }

    @Test
    fun standardCandidatesSweepThreadsAndFlashAttention() {
        val candidates = candidateConfigs(
            BenchmarkSuite.STANDARD,
            SweepHardware(setOf(ComputeBackend.GPU_OPENCL), recommendedThreads = 4, hardwareThreads = 8),
        )
        // Every candidate is measured as recorded: a device profile must never replace its settings.
        assertTrue(candidates.none { it.useDeviceProfile })
        val cpu = candidates.filter { it.backend == ComputeBackend.CPU_ONLY }
        assertEquals(setOf(4, 8, 2), cpu.map { it.cpuThreads }.toSet())
        assertEquals(6, cpu.size)
        assertEquals(2, candidates.count { it.backend == ComputeBackend.GPU_OPENCL })
        // The reference: the CPU at the recommended thread count with flash attention on (#311).
        assertEquals(ComputeBackend.CPU_ONLY, candidates.first().backend)
        assertEquals(4, candidates.first().cpuThreads)
        assertEquals(true, candidates.first().useFlashAttention)
    }

    @Test
    fun settingsParseSuiteAndModelFilter() {
        val settings = BenchmarkSettings.fromArguments(
            mapOf(BenchmarkSettings.SUITE to "Standard", BenchmarkSettings.MODELS to " smollm2-135m-q8_0 ,"),
            cacheDirectory = "/tmp/x",
        )
        assertEquals(BenchmarkSuite.STANDARD, settings.suite)
        assertEquals(listOf(BenchmarkAssets.SMOLLM2_135M_Q8_0), settings.models)
        assertEquals(BenchmarkSuite.SMOKE, BenchmarkSettings.fromArguments(emptyMap(), "/tmp/x").suite)
        assertFailsWith<IllegalArgumentException> { BenchmarkSettings.fromArguments(mapOf(BenchmarkSettings.MODELS to "nope"), "/x") }
        assertFailsWith<IllegalArgumentException> { BenchmarkSuite.parse("huge") }
        val skipping = BenchmarkSettings.fromArguments(mapOf(BenchmarkSettings.SKIP_BACKENDS to "gpu_metal, GPU_VULKAN"), "/x")
        assertEquals(setOf(ComputeBackend.GPU_METAL, ComputeBackend.GPU_VULKAN), skipping.skippedBackends)
        assertFailsWith<IllegalArgumentException> { BenchmarkSettings.fromArguments(mapOf(BenchmarkSettings.SKIP_BACKENDS to "TPU"), "/x") }
    }

    @Test
    fun assetsArePinnedAndUnique() {
        val all = BenchmarkAssets.ALL_MODELS.map { it.asset } + BenchmarkAssets.JFK_WAV
        assertEquals(all.size, all.map { it.id }.toSet().size)
        all.forEach { asset ->
            assertTrue(Regex("^[0-9a-f]{64}$").matches(asset.sha256), asset.id)
            assertTrue(asset.url.startsWith("https://"), asset.id)
            assertTrue("/resolve/main/" !in asset.url, "${asset.id} must pin a revision")
        }
    }

    private fun wavHeader(sampleRate: Int, channels: Int, dataSize: Int): ByteArray {
        val out = ArrayList<Byte>()
        fun tag(s: String) = s.encodeToByteArray().forEach { out += it }
        fun u32(v: Int) = repeat(4) { out += (v shr (8 * it)).toByte() }
        fun u16(v: Int) = repeat(2) { out += (v shr (8 * it)).toByte() }
        tag("RIFF")
        u32(36 + dataSize)
        tag("WAVE")
        tag("fmt ")
        u32(16)
        u16(1)
        u16(channels)
        u32(sampleRate)
        u32(sampleRate * channels * 2)
        u16(channels * 2)
        u16(16)
        tag("data")
        u32(dataSize)
        return out.toByteArray()
    }
}
