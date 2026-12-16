package com.donfuldauer.kggml.samples.showcase.models

import com.donfuldauer.kggml.core.ExperimentalKggmlApi
import com.donfuldauer.kggml.core.ManualMemoryPressureObserver
import com.donfuldauer.kggml.models.DownloadEvent
import com.donfuldauer.kggml.models.HuggingFaceFile
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/** The Hugging Face Hub entry of [TEST_CATALOG] (`hub`). */
object TestHub {
    /** Commit the entry is pinned to. */
    const val COMMIT = "0123456789abcdef0123456789abcdef01234567"

    /** Its catalog SHA-256 (of the bytes `abc`). */
    const val SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
}

/**
 * Test catalog: direct-URL entries (a GGUF LLM with a published SHA-256, a Whisper model and an SD model without one)
 * and a Hugging Face Hub entry (`hub`, resolved before its download starts).
 */
val TEST_CATALOG: List<CatalogModel> = listOf(
    CatalogModel(
        id = "llm",
        displayName = "Test LLM",
        kind = ModelKind.LLM,
        source = CatalogSource.Direct("https://example.invalid/llm.gguf"),
        fileName = "llm.gguf",
        approxSizeBytes = 1000,
        license = "MIT",
        sha256 = "a".repeat(64),
    ),
    CatalogModel(
        id = "whisper",
        displayName = "Test Whisper",
        kind = ModelKind.WHISPER,
        source = CatalogSource.Direct("https://example.invalid/ggml-tiny.bin"),
        fileName = "ggml-tiny.bin",
        approxSizeBytes = 500,
        license = "MIT",
    ),
    CatalogModel(
        id = "sd",
        displayName = "Test SD",
        kind = ModelKind.DIFFUSION,
        source = CatalogSource.Direct("https://example.invalid/sd.safetensors"),
        fileName = "sd.safetensors",
        approxSizeBytes = 2000,
        license = "MIT",
    ),
    hubTestModel(),
)

/** The Hub entry of [TEST_CATALOG]: `owner/repo`'s `hub.gguf` at [TestHub.COMMIT]. */
@OptIn(ExperimentalKggmlApi::class)
private fun hubTestModel() = CatalogModel(
    id = "hub",
    displayName = "Test Hub LLM",
    kind = ModelKind.LLM,
    source = CatalogSource.Hub(HuggingFaceFile("owner/repo", "hub.gguf", TestHub.COMMIT)),
    fileName = "hub.gguf",
    approxSizeBytes = 3,
    license = "MIT",
    sha256 = TestHub.SHA256,
)

val TEST_METADATA = ModelMetadata(
    format = "GGUF v3",
    name = "Tiny Test LM",
    architecture = "llama",
    parameterCount = 494_000_000,
    quantization = "Q4_K_M",
    contextLength = 32_768,
    estimatedPeakRam = RamBreakdown(
        weightsBytes = 400L shl 20,
        kvCacheBytes = 48L shl 20,
        computeBytes = 300L shl 20,
        overheadBytes =
        64L shl 20,
    ),
)

/**
 * In-memory [ModelStore]. Downloads are scripted per file name: the test sends [DownloadEvent]s (or a [Throwable]
 * to fail) through [script]; a [DownloadEvent.Completed] installs the file. Progress events are mirrored into the
 * `.part` size so a later download "resumes"; a [CatalogSource.Hub] model's scripted [Throwable] before its first
 * event stands for a resolution error (the real store resolves inside the flow, before `Started`). [failures] makes
 * an operation (`files`, `sha256`, `delete`, `clearPartialDownloads`) throw, like an unreadable or read-only model
 * directory.
 */
class FakeModelStore(override val directory: String = "/data/models") : ModelStore {
    val files = LinkedHashMap<String, Long>()
    val partials = HashMap<String, Long>()
    val metadata = HashMap<String, ModelMetadata>()
    val digests = HashMap<String, String>()
    val downloadsStarted = mutableListOf<String>()
    val failures = HashMap<String, Throwable>()
    private val scripts = HashMap<String, Channel<Any>>()

    fun script(fileName: String): Channel<Any> = scripts.getOrPut(fileName) { Channel(Channel.UNLIMITED) }

    /**
     * When set, a download flow suspends on it after emitting [DownloadEvent.Completed], as the real downloader's
     * `flowOn` can leave the collector suspended after it handled the event.
     */
    var holdAfterCompleted: CompletableDeferred<Unit>? = null

    override fun files(): List<StoredFile> =
        failures["files"]?.let { throw it } ?: files.map { (name, size) -> StoredFile(name, pathFor(name), size) }

    override fun partialBytes(fileName: String): Long = partials[fileName] ?: 0L

    override fun pathFor(fileName: String): String = "$directory/$fileName"

    override fun download(model: CatalogModel): Flow<DownloadEvent> = flow {
        downloadsStarted += model.fileName
        val channel = script(model.fileName)
        while (true) {
            when (val item = channel.receive()) {
                is Throwable -> {
                    if (item is com.donfuldauer.kggml.models.ChecksumMismatchException) partials.remove(model.fileName)
                    throw item
                }
                is DownloadEvent.Progress -> {
                    partials[model.fileName] = item.downloadedBytes
                    emit(item)
                }
                is DownloadEvent.Completed -> {
                    partials.remove(model.fileName)
                    files[model.fileName] = item.sizeBytes
                    emit(item)
                    holdAfterCompleted?.await()
                    return@flow
                }
                is DownloadEvent -> emit(item)
                else -> error("unexpected script item $item")
            }
        }
    }

    override fun inspect(path: String): ModelMetadata =
        metadata[path] ?: throw com.donfuldauer.kggml.models.ModelFormatException("unknown model format (magic 0x0)")

    override fun sha256(fileName: String): String = failures["sha256"]?.let { throw it } ?: digests[fileName] ?: error("no file $fileName")

    override fun delete(fileName: String): Boolean = failures["delete"]?.let { throw it } ?: (files.remove(fileName) != null)

    override fun clearPartialDownloads(): List<String> =
        failures["clearPartialDownloads"]?.let { throw it } ?: partials.keys.map { "$it.part" }.also { partials.clear() }
}

/** A [ResidentModels] driven by a manual observer (the test "OS"). */
fun testResidents(budgetBytes: Long = 10_000, observer: ManualMemoryPressureObserver = ManualMemoryPressureObserver()) =
    ResidentModels(budgetBytes, observer)

/** An [AutoCloseable] that records whether it was closed. */
class FakeResource(val name: String) : AutoCloseable {
    var closed = false
        private set

    override fun close() {
        closed = true
    }
}
