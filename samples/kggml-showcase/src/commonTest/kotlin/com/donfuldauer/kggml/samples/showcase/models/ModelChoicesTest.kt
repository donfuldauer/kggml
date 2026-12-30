package com.donfuldauer.kggml.samples.showcase.models

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Which downloaded files each feature screen's model picker offers ([choicesFor] / [ModelSlot.accepts]). */
class ModelChoicesTest {
    private fun model(
        id: String,
        kind: ModelKind,
        fileName: String,
        projectorId: String? = null,
        preset: DiffusionPreset? = null,
    ) = CatalogModel(
        id = id,
        displayName = "Model $id",
        kind = kind,
        source = CatalogSource.Direct("https://example.invalid/$fileName"),
        fileName = fileName,
        approxSizeBytes = 1,
        license = "MIT",
        projectorId = projectorId,
        diffusionPreset = preset,
    )

    private val whisper = model("whisper", ModelKind.WHISPER, "ggml-tiny.bin")
    private val llm = model("llm", ModelKind.LLM, "llm.gguf")
    private val vlm = model("vlm", ModelKind.VISION_LLM, "vlm.gguf", projectorId = "proj")
    private val projector = model("proj", ModelKind.VISION_PROJECTOR, "mmproj-vlm.gguf")
    private val sd = model("sd", ModelKind.DIFFUSION, "sd.safetensors")

    private fun installed(model: CatalogModel) =
        CatalogRow(model, phase = DownloadPhase.INSTALLED, installedPath = "/m/${model.fileName}")

    private fun state(rows: List<CatalogRow>, others: List<String> = emptyList()) = ModelManagerState(
        directory = "/m",
        rows = rows,
        otherFiles = others.map { StoredFile(it, "/m/$it", 10) },
    )

    private fun List<ModelChoice>.ids() = map { it.id }

    @Test
    fun onlyInstalledCatalogModelsOfTheSlotsKindsAreOffered() {
        val s = state(
            listOf(
                installed(whisper),
                CatalogRow(llm, phase = DownloadPhase.PARTIAL),
                CatalogRow(sd, phase = DownloadPhase.DOWNLOADING),
                installed(vlm),
            ),
        )
        assertEquals(listOf("whisper"), s.choicesFor(ModelSlot.WHISPER).ids())
        // A paused LLM download is not offered; the installed vision LLM is.
        assertEquals(listOf("vlm"), s.choicesFor(ModelSlot.LLM).ids())
        assertEquals(emptyList(), s.choicesFor(ModelSlot.DIFFUSION))
        assertEquals(emptyList(), s.choicesFor(ModelSlot.VISION_PROJECTOR))
    }

    @Test
    fun aVadModelWithAWrongChecksumIsNotUsed() {
        val vad = installed(model("vad", ModelKind.VAD, "ggml-silero.bin"))
        assertEquals("/m/ggml-silero.bin", state(listOf(installed(whisper), vad)).vadModelPath)
        assertNull(state(listOf(vad.copy(verification = Verification.MISMATCH))).vadModelPath) // #467
        assertNull(state(listOf(CatalogRow(vad.model, phase = DownloadPhase.PARTIAL))).vadModelPath)
    }

    @Test
    fun choiceCarriesTheInstalledPathAndLabel() {
        val choice = state(listOf(installed(sd))).choicesFor(ModelSlot.DIFFUSION).single()
        assertEquals(ModelChoice("sd", "Model sd", "sd.safetensors", "/m/sd.safetensors", null), choice)
    }

    @Test
    fun visionLlmBringsItsInstalledProjector() {
        val withProjector = state(listOf(installed(vlm), installed(projector))).choicesFor(ModelSlot.LLM).single()
        assertEquals("/m/mmproj-vlm.gguf", withProjector.projectorPath)
        assertEquals("vlm.gguf · with its vision projector", withProjector.detail)

        val withoutProjector = state(listOf(installed(vlm), CatalogRow(projector))).choicesFor(ModelSlot.LLM).single()
        assertEquals(null, withoutProjector.projectorPath)
        assertEquals("vlm.gguf · vision projector not downloaded", withoutProjector.detail)

        // A text-only LLM has no projector note.
        assertEquals("llm.gguf", state(listOf(installed(llm))).choicesFor(ModelSlot.LLM).single().detail)
    }

    @Test
    fun diffusionChoiceCarriesTheModelsPreset() {
        val turbo = model("turbo", ModelKind.DIFFUSION, "turbo.gguf", preset = DiffusionPreset(4, 1f, 512))
        val choices = state(listOf(installed(turbo), installed(sd)), others = listOf("x.ckpt")).choicesFor(ModelSlot.DIFFUSION)
        assertEquals(DiffusionPreset(4, 1f, 512), choices[0].diffusionPreset)
        assertEquals("turbo.gguf · uses 4 steps, CFG 1, 512x512", choices[0].detail)
        assertEquals(null, choices[1].diffusionPreset, "no preset: the screen keeps its settings")
        assertEquals(null, choices[2].diffusionPreset, "other files have none")
    }

    @Test
    fun theCatalogsFastDiffusionModelIsPinnedVerifiedAndPreset() {
        val turbo = DEFAULT_MODEL_CATALOG.single { it.id == "sd-turbo-q8" }
        assertEquals(ModelKind.DIFFUSION, turbo.kind)
        assertTrue(turbo.source is CatalogSource.Hub, "resolved on the Hugging Face Hub")
        assertEquals(64, turbo.sha256?.length, "the upstream SHA-256 is verified on download")
        val preset = turbo.diffusionPreset!!
        assertEquals(1f, preset.cfgScale, "turbo models run without classifier-free guidance")
        assertTrue(preset.steps in 1..8)
        assertEquals(512, preset.size, "SD-Turbo only produces usable images at 512x512")
        assertTrue("Powered by Stability AI" in turbo.license, "attribution required by the Stability AI Community License")
        // Offered before the slow SD 1.5 model.
        val diffusion = DEFAULT_MODEL_CATALOG.filter { it.kind == ModelKind.DIFFUSION }.map { it.id }
        assertEquals("sd-turbo-q8", diffusion.first())
    }

    @Test
    @OptIn(ExperimentalKggmlApi::class)
    fun everyCatalogModelIsPinnedAndHasItsDigest() {
        DEFAULT_MODEL_CATALOG.forEach { model ->
            assertTrue(Regex("^[0-9a-f]{64}$").matches(model.sha256.orEmpty()), "${model.id} has a SHA-256")
            when (val source = model.source) {
                is CatalogSource.Hub -> {
                    assertTrue(source.file.isPinned, "${model.id} is pinned to a commit: ${source.file}")
                    assertEquals(source.file.fileName, model.fileName, model.id)
                }
                // Only the upscaler is not on the Hub: a versioned GitHub release asset.
                is CatalogSource.Direct -> {
                    assertEquals(ModelKind.UPSCALER, model.kind, model.id)
                    assertTrue(source.url.startsWith("https://github.com/") && "/releases/download/v" in source.url, source.url)
                    assertEquals(model.fileName, source.url.substringAfterLast('/'), model.id)
                }
            }
        }
    }

    @Test
    fun theCatalogsUpscalerIsVerifiedAndOfferedOnlyForUpscaling() {
        val upscaler = DEFAULT_MODEL_CATALOG.single { it.kind == ModelKind.UPSCALER }
        assertEquals("realesrgan-x4plus-anime-6b", upscaler.id)
        assertEquals("RealESRGAN_x4plus_anime_6B.pth", upscaler.fileName)
        assertEquals(17_938_799L, upscaler.approxSizeBytes)
        assertEquals("BSD-3-Clause", upscaler.license)
        assertEquals("f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da", upscaler.sha256)
        assertEquals(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
            assertIs<CatalogSource.Direct>(upscaler.source).url,
        )

        val esrgan = model("esrgan", ModelKind.UPSCALER, "RealESRGAN_x4plus.pth")
        val s = state(listOf(installed(esrgan), installed(sd), installed(llm)), others = listOf("4x-UltraSharp.pth"))
        assertEquals(listOf("esrgan", "4x-UltraSharp.pth"), s.choicesFor(ModelSlot.UPSCALER).ids())
        ModelSlot.entries.filter { it != ModelSlot.UPSCALER }.forEach { slot ->
            assertTrue(s.choicesFor(slot).none { it.id == "esrgan" || it.id.endsWith(".pth") }, "not offered to $slot")
        }
        assertTrue(ModelSlot.UPSCALER.accepts("x.PTH"))
        assertFalse(ModelSlot.UPSCALER.accepts("x.safetensors"), "a stray .safetensors is offered to diffusion")
    }

    @Test
    fun presetLabelAndValidation() {
        assertEquals("4 steps, CFG 1, 512x512", DiffusionPreset(4, 1f, 512).label)
        assertEquals("20 steps, CFG 7.5, 384x384", DiffusionPreset(20, 7.5f, 384).label)
        kotlin.test.assertFailsWith<IllegalArgumentException> { DiffusionPreset(0, 1f, 512) }
        kotlin.test.assertFailsWith<IllegalArgumentException> { DiffusionPreset(4, 0.5f, 512) }
    }

    @Test
    fun otherFilesInTheModelFolderAreMatchedByExtensionAfterTheCatalogModels() {
        val s = state(
            rows = listOf(installed(llm), installed(projector)),
            others = listOf(
                "zeta.gguf",
                "ggml-base.en.bin",
                "mmproj-extra.GGUF",
                "alpha.gguf",
                "notes.txt",
                "sd-xl.ckpt",
                "v2.safetensors",
            ),
        )
        // Catalog first, then other files sorted by name; projectors (mmproj…) are kept apart from LLMs.
        assertEquals(listOf("llm", "alpha.gguf", "zeta.gguf"), s.choicesFor(ModelSlot.LLM).ids())
        assertEquals(listOf("proj", "mmproj-extra.GGUF"), s.choicesFor(ModelSlot.VISION_PROJECTOR).ids())
        assertEquals(listOf("ggml-base.en.bin"), s.choicesFor(ModelSlot.WHISPER).ids())
        assertEquals(listOf("sd-xl.ckpt", "v2.safetensors"), s.choicesFor(ModelSlot.DIFFUSION).ids())

        val other = s.choicesFor(ModelSlot.WHISPER).single()
        assertEquals(ModelChoice("ggml-base.en.bin", "ggml-base.en.bin", "Other file in the model folder", "/m/ggml-base.en.bin"), other)
    }

    @Test
    fun slotAcceptsFilesByExtensionCaseInsensitively() {
        assertTrue(ModelSlot.WHISPER.accepts("GGML-SMALL.BIN"))
        assertFalse(ModelSlot.WHISPER.accepts("model.gguf"))
        assertFalse(ModelSlot.WHISPER.accepts("bin"), "no extension")
        assertTrue(ModelSlot.LLM.accepts("Qwen.GGUF"))
        assertFalse(ModelSlot.LLM.accepts("MMPROJ-model.gguf"))
        assertTrue(ModelSlot.VISION_PROJECTOR.accepts("model-mmproj-f16.gguf"))
        assertFalse(ModelSlot.VISION_PROJECTOR.accepts("model.gguf"))
        assertTrue(ModelSlot.DIFFUSION.accepts("x.CKPT"))
        assertFalse(ModelSlot.DIFFUSION.accepts("x.gguf"), "a stray GGUF is offered to the LLM screen, not diffusion")
    }

    @Test
    fun moonshineModelsGoToTheWhisperStudioNeverToTheLlmScreen() {
        // #402: Moonshine streaming GGUFs are speech models for kggml-transcribe.
        assertTrue(ModelSlot.WHISPER.accepts("moonshine-streaming-small-F16.GGUF"))
        assertFalse(ModelSlot.LLM.accepts("moonshine-streaming-tiny-Q8_0.gguf"))
        assertTrue(isMoonshineFile("/m/Moonshine-Streaming-Tiny-Q8_0.gguf"))
        assertFalse(isMoonshineFile("/m/moonshine.bin"), "a ggml .bin is whisper.cpp's")
        val moonshine = model("moonshine", ModelKind.MOONSHINE, "moonshine-streaming-tiny-Q8_0.gguf")
        val s = state(listOf(installed(whisper), installed(moonshine), installed(llm)))
        assertEquals(listOf("whisper", "moonshine"), s.choicesFor(ModelSlot.WHISPER).ids())
        assertEquals(listOf("llm"), s.choicesFor(ModelSlot.LLM).ids())
        val catalog = DEFAULT_MODEL_CATALOG.single { it.kind == ModelKind.MOONSHINE }
        assertTrue(isMoonshineFile(catalog.fileName), "the catalog's Moonshine model is routed to TranscribeEngine")
    }

    @Test
    fun fastConformerModelsGoToTheWhisperStudioAndNemotronLlmsStayLlms() {
        // #506: Nemotron 3.5 ASR and Parakeet GGUFs are speech models for kggml-transcribe's FastConformer add-on.
        assertTrue(isFastConformerFile("/m/nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf"))
        assertTrue(isFastConformerFile("/m/Nemotron-Speech-Streaming-EN-0.6B-F16.GGUF"))
        assertTrue(isFastConformerFile("/m/parakeet-tdt-0.6b-v3-Q4_K_M.gguf"))
        assertFalse(isFastConformerFile("/m/Llama-3.1-Nemotron-Nano-8B-v1-Q4_K_M.gguf"), "a Nemotron LLM is an LLM")
        assertFalse(isFastConformerFile("/m/parakeet.bin"), "a ggml .bin is whisper.cpp's")
        // Only the file name decides, never a folder's name (either separator).
        assertFalse(isFastConformerFile("/models/parakeet/moonshine-streaming-tiny-Q8_0.gguf"))
        assertFalse(isFastConformerFile("C:\\models\\nemotron-asr\\moonshine-streaming-tiny-Q8_0.gguf"))
        assertTrue(isFastConformerFile("C:\\models\\parakeet-tdt-0.6b-v3-Q4_K_M.gguf"))
        assertTrue(isMoonshineFile("/models/parakeet/moonshine-streaming-tiny-Q8_0.gguf"))
        assertFalse(isMoonshineFile("/models/moonshine/parakeet-tdt-0.6b-v3-Q4_K_M.gguf"))
        assertFalse(isMoonshineFile("C:\\moonshine\\qwen.gguf"))
        assertFalse(isMoonshineFile("/m/parakeet-tdt-0.6b-v3-Q4_K_M.gguf"))
        assertTrue(isTranscribeFile("/m/parakeet-tdt-0.6b-v3-Q4_K_M.gguf"))
        assertTrue(ModelSlot.WHISPER.accepts("nemotron-3.5-asr-streaming-0.6b-Q4_K_M.gguf"))
        assertFalse(ModelSlot.LLM.accepts("parakeet-tdt-0.6b-v3-Q4_K_M.gguf"))
        assertTrue(ModelSlot.LLM.accepts("Llama-3.1-Nemotron-Nano-8B-v1-Q4_K_M.gguf"))

        val catalog = DEFAULT_MODEL_CATALOG.filter { it.kind == ModelKind.FASTCONFORMER }
        assertEquals(listOf("nemotron-3.5-asr-streaming-q4km", "parakeet-tdt-0.6b-v3-q4km"), catalog.map { it.id })
        catalog.forEach { model ->
            assertTrue(isFastConformerFile(model.fileName), "${model.id} is routed to TranscribeEngine with the add-on")
            assertTrue(ModelKind.FASTCONFORMER in ModelSlot.WHISPER.kinds)
        }
        val (nemotron, parakeet) = catalog
        assertEquals("OpenMDW-1.1", nemotron.license)
        assertNull(nemotron.attribution)
        assertEquals("CC-BY-4.0", parakeet.license)
        val attribution = assertNotNull(parakeet.attribution, "CC BY 4.0 requires an attribution")
        assertEquals(ModelAttributions.PARAKEET_TDT_V3, attribution)
        listOf("Parakeet TDT 0.6B v3", "NVIDIA", "CC BY 4.0", "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3", "Modified")
            .forEach { assertContains(attribution, it) }
        val s = state(listOf(installed(whisper)) + catalog.map(::installed) + installed(llm))
        assertEquals(
            listOf("whisper", "nemotron-3.5-asr-streaming-q4km", "parakeet-tdt-0.6b-v3-q4km"),
            s.choicesFor(ModelSlot.WHISPER).ids(),
        )
        assertEquals(listOf("llm"), s.choicesFor(ModelSlot.LLM).ids())
    }

    @Test
    fun textToSpeechFilesAreOfferedOnlyAsVoices() {
        val voice = model("voice", ModelKind.TEXT_TO_SPEECH, "Kokoro-82M-F32.gguf", projectorId = "voice-proj")
        val voiceProjector = model("voice-proj", ModelKind.TEXT_TO_SPEECH_PROJECTOR, "mmproj-Kokoro-82M-F16.gguf")
        val others = listOf("pocket-tts-en.gguf", "mmproj-pocket-tts-en.gguf", "qwen.gguf")
        val s = state(listOf(installed(voice), installed(voiceProjector)), others)
        val choices = s.choicesFor(ModelSlot.TEXT_TO_SPEECH)
        assertEquals(listOf("voice", "pocket-tts-en.gguf"), choices.ids())
        assertEquals("/m/mmproj-Kokoro-82M-F16.gguf", choices.first().projectorPath)
        assertEquals("Kokoro-82M-F32.gguf · with its projector", choices.first().detail)
        assertEquals(listOf("qwen.gguf"), s.choicesFor(ModelSlot.LLM).ids())
        assertEquals(emptyList(), s.choicesFor(ModelSlot.VISION_PROJECTOR))

        // The catalog's own pair: the projector is in the catalog, and both files are recognised by name too.
        val catalogVoice = DEFAULT_MODEL_CATALOG.single { it.kind == ModelKind.TEXT_TO_SPEECH }
        val catalogProjector = DEFAULT_MODEL_CATALOG.single { it.id == catalogVoice.projectorId }
        assertEquals(ModelKind.TEXT_TO_SPEECH_PROJECTOR, catalogProjector.kind)
        assertTrue(isTextToSpeechFile(catalogVoice.fileName) && isTextToSpeechFile(catalogProjector.fileName))
    }
}
