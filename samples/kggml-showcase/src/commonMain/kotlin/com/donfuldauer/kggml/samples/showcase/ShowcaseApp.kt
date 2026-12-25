package com.donfuldauer.kggml.samples.showcase

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.MemoryPressureObserver
import com.donfuldauer.kggml.samples.showcase.diffusion.DiffusionImageGeneratorFactory
import com.donfuldauer.kggml.samples.showcase.diffusion.DiffusionStudioController
import com.donfuldauer.kggml.samples.showcase.diffusion.DiffusionStudioScreen
import com.donfuldauer.kggml.samples.showcase.diffusion.EsrganResultUpscalerFactory
import com.donfuldauer.kggml.samples.showcase.diffusion.ImageGeneratorFactory
import com.donfuldauer.kggml.samples.showcase.diffusion.ResultUpscalerFactory
import com.donfuldauer.kggml.samples.showcase.llm.ChatModelFactory
import com.donfuldauer.kggml.samples.showcase.llm.ImageSource
import com.donfuldauer.kggml.samples.showcase.llm.LlamaChatModelFactory
import com.donfuldauer.kggml.samples.showcase.llm.LlmChatController
import com.donfuldauer.kggml.samples.showcase.llm.LlmChatScreen
import com.donfuldauer.kggml.samples.showcase.models.CatalogModel
import com.donfuldauer.kggml.samples.showcase.models.DEFAULT_MODEL_CATALOG
import com.donfuldauer.kggml.samples.showcase.models.DiskModelStore
import com.donfuldauer.kggml.samples.showcase.models.ModelKind
import com.donfuldauer.kggml.samples.showcase.models.ModelManagerController
import com.donfuldauer.kggml.samples.showcase.models.ModelManagerScreen
import com.donfuldauer.kggml.samples.showcase.models.ModelManagerState
import com.donfuldauer.kggml.samples.showcase.models.ModelSlot
import com.donfuldauer.kggml.samples.showcase.models.ModelStore
import com.donfuldauer.kggml.samples.showcase.models.ResidentModels
import com.donfuldauer.kggml.samples.showcase.models.ResidentState
import com.donfuldauer.kggml.samples.showcase.models.choicesFor
import com.donfuldauer.kggml.samples.showcase.speech.AudioPlayback
import com.donfuldauer.kggml.samples.showcase.speech.SpeakButton
import com.donfuldauer.kggml.samples.showcase.speech.SpeechController
import com.donfuldauer.kggml.samples.showcase.speech.SpeechPanel
import com.donfuldauer.kggml.samples.showcase.speech.SpeechVoiceFactory
import com.donfuldauer.kggml.samples.showcase.speech.SpokenMessage
import com.donfuldauer.kggml.samples.showcase.speech.SynthesizerVoiceFactory
import com.donfuldauer.kggml.samples.showcase.speech.platformAudioPlayback
import com.donfuldauer.kggml.samples.showcase.whisper.AudioCapture
import com.donfuldauer.kggml.samples.showcase.whisper.AudioGate
import com.donfuldauer.kggml.samples.showcase.whisper.SpeechTranscriberFactory
import com.donfuldauer.kggml.samples.showcase.whisper.TranscriberFactory
import com.donfuldauer.kggml.samples.showcase.whisper.WhisperStudioController
import com.donfuldauer.kggml.samples.showcase.whisper.WhisperStudioScreen
import com.donfuldauer.kggml.samples.showcase.whisper.defaultWhisperModelPath
import com.donfuldauer.kggml.samples.showcase.whisper.platformAudioCapture
import com.donfuldauer.kggml.samples.showcase.whisper.readAudioFile
import com.donfuldauer.kggml.samples.showcase.whisper.supportsBackgroundStress
import kotlin.random.Random
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** Platform services used by the Whisper Studio; replaced by deterministic fakes in UI tests. */
data class WhisperStudioEnvironment(
    val transcriberFactory: TranscriberFactory = SpeechTranscriberFactory(),
    val audioCapture: AudioCapture? = platformAudioCapture(),
    val readFile: (String) -> ByteArray = ::readAudioFile,
    val initialModelPath: String = defaultWhisperModelPath(),
    val backgroundStressSupported: Boolean = supportsBackgroundStress,
    val initialBackend: ComputeBackend = ComputeBackend.AUTO,
)

/**
 * Storage, memory-pressure source and catalog of the Model Manager (and the resident engine cache shared by the
 * Chat and Diffusion screens); replaced by fakes in UI tests.
 */
data class ModelManagerEnvironment(
    val store: ModelStore = DiskModelStore(defaultModelDirectory()),
    val memoryObserver: MemoryPressureObserver = createMemoryPressureObserver(),
    val residentBudgetBytes: Long = defaultResidentBudgetBytes(),
    val catalog: List<CatalogModel> = DEFAULT_MODEL_CATALOG,
)

/** Engine factory, image picker, microphone and file access of the LLM screen. */
data class LlmChatEnvironment(
    val modelFactory: ChatModelFactory = LlamaChatModelFactory,
    val imageSource: ImageSource = platformImageSource(),
    /** The microphone of the chat's "Attach audio" (the Whisper Studio's recorder, same permission handling). */
    val audioCapture: AudioCapture? = platformAudioCapture(),
    val readFile: (String) -> ByteArray = ::readLocalFile,
    val initialModelPath: String = "",
    /** Sampler seed of chat replies (`null`: random per reply); fixed by tests for deterministic output. */
    val chatSeed: Long? = null,
    val initialBackend: ComputeBackend = ComputeBackend.AUTO,
    /** Opens the text-to-speech model of "Speak" and the voice conversation (`SpeechSynthesizer`). */
    val voiceFactory: SpeechVoiceFactory = SynthesizerVoiceFactory,
    val playback: AudioPlayback = platformAudioPlayback(),
)

/** Engine and upscaler factories and export target of the Diffusion Image Studio. */
data class DiffusionStudioEnvironment(
    val generatorFactory: ImageGeneratorFactory = DiffusionImageGeneratorFactory,
    /** Opens the upscaler of the "Upscale" action (`kggml-upscaler`), offered once an upscaler model is installed. */
    val upscalerFactory: ResultUpscalerFactory? = EsrganResultUpscalerFactory,
    val writeFile: (String, ByteArray) -> Unit = ::writeLocalFile,
    val exportDirectory: String = defaultExportDirectory(),
    val initialModelPath: String = "",
    val random: Random = Random.Default,
    val initialBackend: ComputeBackend = ComputeBackend.AUTO,
)

/**
 * Root of the showcase: a navigation shell over [ShowcaseDestination]s.
 *
 * @param inspector runtime source for the Hardware Backend Inspector (faked in UI tests).
 * @param ioDispatcher dispatcher for blocking native runtime calls and file I/O (never the UI thread).
 * @param whisperEnvironment engine factory, microphone and file access of the Whisper Studio.
 * @param modelEnvironment model storage, catalog and OS memory-pressure source of the Model Manager.
 * @param llmEnvironment engine factory, image source and microphone of the LLM screen.
 * @param diffusionEnvironment engine factory and export target of the Diffusion Image Studio.
 */
@Composable
fun ShowcaseApp(
    inspector: RuntimeInspector = KggmlRuntimeInspector,
    ioDispatcher: CoroutineDispatcher = Dispatchers.Default,
    initialDestination: ShowcaseDestination = ShowcaseDestination.BACKEND_INSPECTOR,
    whisperEnvironment: WhisperStudioEnvironment = remember { WhisperStudioEnvironment() },
    modelEnvironment: ModelManagerEnvironment = remember { ModelManagerEnvironment() },
    llmEnvironment: LlmChatEnvironment = remember { LlmChatEnvironment() },
    diffusionEnvironment: DiffusionStudioEnvironment = remember { DiffusionStudioEnvironment() },
) {
    var selectedName by rememberSaveable { mutableStateOf(initialDestination.name) }
    // Controllers are hoisted above the navigation so dictation, downloads and generations keep running while other
    // screens are shown.
    val scope = rememberCoroutineScope()
    val audioGate = remember { AudioGate() }
    val whisperStudio = remember(whisperEnvironment, ioDispatcher) {
        WhisperStudioController(
            scope = scope,
            factory = whisperEnvironment.transcriberFactory,
            capture = whisperEnvironment.audioCapture,
            readFile = whisperEnvironment.readFile,
            ioDispatcher = ioDispatcher,
            initialModelPath = whisperEnvironment.initialModelPath,
            backgroundStressSupported = whisperEnvironment.backgroundStressSupported,
            initialBackend = whisperEnvironment.initialBackend,
            audioGate = audioGate,
        )
    }
    DisposableEffect(whisperStudio) { onDispose { whisperStudio.close() } }

    val residents = remember(modelEnvironment) {
        ResidentModels(modelEnvironment.residentBudgetBytes, modelEnvironment.memoryObserver)
    }
    DisposableEffect(residents) {
        onDispose {
            residents.close()
            (modelEnvironment.memoryObserver as? AutoCloseable)?.close()
        }
    }
    val llmChat = remember(llmEnvironment, residents, ioDispatcher) {
        LlmChatController(
            scope = scope,
            factory = llmEnvironment.modelFactory,
            residents = residents,
            ioDispatcher = ioDispatcher,
            imageSource = llmEnvironment.imageSource,
            audioCapture = llmEnvironment.audioCapture,
            readFile = llmEnvironment.readFile,
            initialModelPath = llmEnvironment.initialModelPath,
            chatSeed = llmEnvironment.chatSeed,
            initialBackend = llmEnvironment.initialBackend,
            audioGate = audioGate,
        )
    }
    DisposableEffect(llmChat) { onDispose { llmChat.close() } }
    val speech = remember(llmChat, whisperEnvironment) {
        SpeechController(
            scope = scope,
            factory = llmEnvironment.voiceFactory,
            playback = llmEnvironment.playback,
            chat = llmChat,
            transcriberFactory = whisperEnvironment.transcriberFactory,
            residents = residents,
            ioDispatcher = ioDispatcher,
            audioCapture = llmEnvironment.audioCapture,
            audioGate = audioGate,
        )
    }
    DisposableEffect(speech) { onDispose { speech.close() } }
    val diffusionStudio = remember(diffusionEnvironment, residents, ioDispatcher) {
        DiffusionStudioController(
            scope = scope,
            factory = diffusionEnvironment.generatorFactory,
            residents = residents,
            ioDispatcher = ioDispatcher,
            writeFile = diffusionEnvironment.writeFile,
            exportDirectory = diffusionEnvironment.exportDirectory,
            initialModelPath = diffusionEnvironment.initialModelPath,
            random = diffusionEnvironment.random,
            initialBackend = diffusionEnvironment.initialBackend,
            upscalerFactory = diffusionEnvironment.upscalerFactory,
        )
    }
    DisposableEffect(diffusionStudio) { onDispose { diffusionStudio.close() } }
    val modelManager = remember(modelEnvironment, residents, ioDispatcher) {
        lateinit var manager: ModelManagerController
        manager = ModelManagerController(
            scope = scope,
            store = modelEnvironment.store,
            residents = residents,
            ioDispatcher = ioDispatcher,
            catalog = modelEnvironment.catalog,
            onUseModel = { model, path ->
                when (model.kind) {
                    ModelKind.WHISPER, ModelKind.MOONSHINE, ModelKind.FASTCONFORMER -> {
                        whisperStudio.setModelPath(path)
                        selectedName = ShowcaseDestination.WHISPER_STUDIO.name
                    }

                    ModelKind.VAD -> {
                        whisperStudio.setVadModelPath(path)
                        whisperStudio.setSileroVad(true)
                        selectedName = ShowcaseDestination.WHISPER_STUDIO.name
                    }

                    ModelKind.LLM, ModelKind.VISION_LLM -> {
                        llmChat.useModel(path, manager.projectorOf(model))
                        selectedName = ShowcaseDestination.LLM_CHAT.name
                    }

                    ModelKind.VISION_PROJECTOR -> {
                        llmChat.useProjector(path)
                        selectedName = ShowcaseDestination.LLM_CHAT.name
                    }

                    ModelKind.DIFFUSION -> {
                        diffusionStudio.useModel(path, model.diffusionPreset)
                        selectedName = ShowcaseDestination.DIFFUSION_STUDIO.name
                    }

                    ModelKind.UPSCALER -> {
                        diffusionStudio.useUpscaler(path)
                        selectedName = ShowcaseDestination.DIFFUSION_STUDIO.name
                    }

                    ModelKind.TEXT_TO_SPEECH, ModelKind.TEXT_TO_SPEECH_PROJECTOR -> {
                        speech.useCatalogModel(model, path, manager.projectorOf(model))
                        selectedName = ShowcaseDestination.LLM_CHAT.name
                    }
                }
            },
        )
        manager
    }
    DisposableEffect(modelManager) { onDispose { modelManager.close() } }
    val resident by residents.state.collectAsState()
    // Downloaded models the feature screens offer next to a custom path.
    val models by modelManager.state.collectAsState()
    InstalledModelEffects(models, whisperStudio, diffusionStudio, speech)

    MaterialTheme {
        val selected = ShowcaseDestination.valueOf(selectedName)
        Scaffold(
            bottomBar = {
                NavigationBar {
                    ShowcaseDestination.entries.forEach { destination ->
                        NavigationBarItem(
                            selected = destination == selected,
                            onClick = { selectedName = destination.name },
                            icon = { Text(destination.shortLabel.take(1)) },
                            label = { Text(destination.shortLabel) },
                            modifier = Modifier.testTag(destination.navTag),
                        )
                    }
                }
            },
        ) { padding ->
            Surface(modifier = Modifier.fillMaxSize().padding(padding)) {
                when (selected) {
                    ShowcaseDestination.BACKEND_INSPECTOR -> BackendInspectorScreen(inspector, ioDispatcher)
                    ShowcaseDestination.MODEL_MANAGER -> ModelManagerScreen(modelManager)
                    ShowcaseDestination.WHISPER_STUDIO -> WhisperStudioScreen(whisperStudio, models.choicesFor(ModelSlot.WHISPER))
                    ShowcaseDestination.LLM_CHAT -> SpeakingChatScreen(llmChat, speech, resident, models)
                    ShowcaseDestination.DIFFUSION_STUDIO -> DiffusionStudioScreen(diffusionStudio, models.choicesFor(ModelSlot.DIFFUSION))
                }
            }
        }
    }
}

/** The installed projector of [model], if it needs one and it is downloaded. */
private fun ModelManagerController.projectorOf(model: CatalogModel): String? =
    model.projectorId?.let { id -> state.value.rows.firstOrNull { it.model.id == id }?.installedPath }

/** Uses the downloaded [model] at [path]: a voice (with its [projector]) or the projector of one. */
private fun SpeechController.useCatalogModel(model: CatalogModel, path: String, projector: String?) =
    if (model.kind == ModelKind.TEXT_TO_SPEECH) useModel(path, projector) else setProjectorPath(path)

/** The chat with its voice: "Speak" under every answer and the voice conversation below (#414). */
@Composable
private fun SpeakingChatScreen(chat: LlmChatController, speech: SpeechController, resident: ResidentState, models: ModelManagerState) {
    val chatState by chat.state.collectAsState()
    LlmChatScreen(
        chat,
        resident,
        modelChoices = models.choicesFor(ModelSlot.LLM),
        projectorChoices = models.choicesFor(ModelSlot.VISION_PROJECTOR),
        messageActions = { index, text ->
            SpeakButton(SpokenMessage(chatState.conversation, index), text, speech, chatState.isRecordingAudio)
        },
        chatFooter = {
            SpeechPanel(speech, !chatState.isIdle, models.choicesFor(ModelSlot.TEXT_TO_SPEECH), models.choicesFor(ModelSlot.WHISPER))
        },
    )
}

/** Keeps the feature screens in step with the installed models (out of [ShowcaseApp] to keep it within detekt's limits). */
@Composable
private fun InstalledModelEffects(
    models: ModelManagerState,
    whisperStudio: WhisperStudioController,
    diffusionStudio: DiffusionStudioController,
    speech: SpeechController,
) {
    // "Speak" and the voice conversation use downloaded models without further setup (#414).
    val voice = models.choicesFor(ModelSlot.TEXT_TO_SPEECH).firstOrNull { it.projectorPath != null }
    val transcriber = models.choicesFor(ModelSlot.WHISPER).firstOrNull()
    LaunchedEffect(speech, voice, transcriber) { speech.offerInstalled(voice, transcriber) }
    // The Diffusion Studio's "Upscale" action uses an installed upscaler model; it disappears when none is left (#292).
    val upscalerPaths = models.choicesFor(ModelSlot.UPSCALER).map { it.path }
    LaunchedEffect(diffusionStudio, upscalerPaths) { diffusionStudio.setUpscalerChoices(upscalerPaths) }
    // The Whisper Studio's Silero VAD toggle follows the downloaded VAD model (#302).
    val vadModelPath = models.rows.firstOrNull { it.model.kind == ModelKind.VAD && it.isInstalled }?.installedPath
    LaunchedEffect(whisperStudio, vadModelPath) { whisperStudio.setVadModelPath(vadModelPath) }
}

@Composable
fun BackendInspectorScreen(inspector: RuntimeInspector, ioDispatcher: CoroutineDispatcher) {
    var refreshCount by remember { mutableIntStateOf(0) }
    var state by remember { mutableStateOf<BackendInspectorState>(BackendInspectorState.Loading) }
    LaunchedEffect(inspector, refreshCount) {
        state = BackendInspectorState.Loading
        state = withContext(ioDispatcher) { loadInspectorState(inspector) }
    }
    BackendInspectorContent(state = state, onRefresh = { refreshCount++ })
}

@Composable
fun BackendInspectorContent(state: BackendInspectorState, onRefresh: () -> Unit) {
    val destination = ShowcaseDestination.BACKEND_INSPECTOR
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp)
            .testTag(destination.screenTag),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(destination.title, style = MaterialTheme.typography.headlineSmall)
        Text(destination.summary, style = MaterialTheme.typography.bodyMedium)
        when (state) {
            BackendInspectorState.Loading -> Row(verticalAlignment = Alignment.CenterVertically) {
                CircularProgressIndicator(modifier = Modifier.testTag("inspector-loading"))
                Spacer(Modifier.width(12.dp))
                Text("Querying the Kggml runtime…")
            }

            is BackendInspectorState.Failed -> Card(modifier = Modifier.fillMaxWidth().testTag("inspector-error")) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Native runtime unavailable", fontWeight = FontWeight.Bold)
                    Text(state.message, style = MaterialTheme.typography.bodySmall)
                    Text(
                        "Ensure the platform native libraries are packaged or set kggml.native.path to a native runtime directory.",
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
            }

            is BackendInspectorState.Ready -> {
                state.rows.forEach { row -> BackendRowCard(row) }
                Card(modifier = Modifier.fillMaxWidth().testTag("inspector-metadata")) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text("Runtime", fontWeight = FontWeight.Bold)
                        Text("Recommended threads (P-cores): ${state.recommendedThreadCount}")
                        Text("Hardware threads: ${state.hardwareThreadCount}")
                        Text("Kggml runtime: ${state.info.runtimeVersion}")
                        Text("ggml: ${state.info.ggmlVersion} (${state.info.ggmlCommit.take(12)})")
                        Text("Core ML capability: ${if (state.info.hasCoreMl) "yes" else "no"}")
                    }
                }
            }
        }
        Button(onClick = onRefresh, enabled = state !is BackendInspectorState.Loading, modifier = Modifier.testTag("inspector-refresh")) {
            Text("Refresh")
        }
    }
}

@Composable
private fun BackendRowCard(row: BackendRow) {
    Card(modifier = Modifier.fillMaxWidth().testTag(row.testTag)) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(16.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f)) {
                Text(row.label, fontWeight = FontWeight.Bold)
                Text(row.status.label, style = MaterialTheme.typography.bodySmall)
                row.reason?.let {
                    Text(it, style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag("${row.testTag}-reason"))
                }
                if (row.deviceNames.isNotEmpty()) {
                    Text(
                        row.deviceNames.joinToString(),
                        style = MaterialTheme.typography.bodySmall,
                        modifier = Modifier.testTag("${row.testTag}-devices"),
                    )
                }
            }
            if (row.deviceCount > 0) Text("${row.deviceCount} device(s)")
        }
    }
}
