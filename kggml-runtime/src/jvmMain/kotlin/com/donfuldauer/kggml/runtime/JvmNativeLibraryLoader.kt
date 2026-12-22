package com.donfuldauer.kggml.runtime

import java.io.File
import java.io.IOException
import java.io.InputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * Locates and loads the Kggml native runtime on JVM Desktop (macOS arm64, Linux and Windows on x86_64 and arm64).
 *
 * Lookup order:
 * 1. **Explicit directory** — the `kggml.native.path` system property (or `KGGML_NATIVE_PATH` environment
 *    variable) naming a directory that holds the shared libraries (e.g. `build/native/lib`).
 * 2. **Bundled in the jar** — `/kggml/native/<platform>/index.txt` lists the bundled file names in load order;
 *    they are extracted together into a private temporary directory (so `$ORIGIN` / `@loader_path` sibling
 *    lookups keep working) and loaded from there.
 * 3. **`java.library.path`** — `System.loadLibrary("kggml_runtime_jni")`.
 *
 * Libraries are loaded explicitly in dependency order (ggml first, the JNI bridge last), so each library's
 * dependencies are already resident when it is loaded, independent of RPATH.
 *
 * Then the GPU backend modules of the optional desktop add-ons ([BACKEND_MODULES]) are registered with the runtime
 * before it is initialized: from the `kggml.native.addons.path` directory (or `KGGML_NATIVE_ADDONS_PATH`), else from
 * `/kggml/native-addons/<platform>/<module>/` in an add-on jar (`kggml-runtime-vulkan`). A module that is absent or
 * fails to load (no Vulkan loader or driver) leaves the runtime on the CPU.
 */
internal object JvmNativeLibraryLoader {
    const val PATH_PROPERTY: String = "kggml.native.path"
    const val PATH_ENV: String = "KGGML_NATIVE_PATH"
    const val RESOURCE_ROOT: String = "/kggml/native"
    const val INDEX_FILE: String = "index.txt"
    const val JNI_LIBRARY: String = "kggml_runtime_jni"
    const val ADDONS_PATH_PROPERTY: String = "kggml.native.addons.path"
    const val ADDONS_PATH_ENV: String = "KGGML_NATIVE_ADDONS_PATH"
    const val ADDONS_RESOURCE_ROOT: String = "/kggml/native-addons"

    /**
     * ggml backend modules shipped by the optional desktop add-on jars, by library base name: `kggml-runtime-vulkan`
     * carries `ggml-vulkan` for Linux and Windows (macOS uses Metal, linked into the runtime).
     */
    val BACKEND_MODULES: List<String> = listOf("ggml-vulkan")

    /** The [BackendKind] each of [BACKEND_MODULES] registers. */
    private val MODULE_KINDS: Map<String, Int> = mapOf("ggml-vulkan" to BackendKind.VULKAN)

    /** Library base names in dependency (load) order, and whether each is required. */
    val LOAD_ORDER: List<Pair<String, Boolean>> = listOf(
        "ggml-base" to true,
        "ggml-cpu" to false,
        "ggml-blas" to false,
        "ggml-metal" to false,
        "ggml-vulkan" to false,
        "ggml" to true,
        "kggml_runtime" to true,
        JNI_LIBRARY to true,
    )

    @Volatile
    private var loadedFrom: String? = null

    /** Set once the runtime is loaded and its add-ons registered (or their registration failed): callers stop waiting. */
    @Volatile
    private var ready = false

    /** Human-readable origin of the loaded libraries (directory, `jar:<platform>` or `java.library.path`). */
    val origin: String?
        get() = loadedFrom

    /**
     * The private temporary directory the bundled runtime was extracted to (`null` unless it was loaded from the jar).
     * [JvmEngineLibraryLoader] extracts an engine's bundled libraries next to it, so their `$ORIGIN` / `@loader_path`
     * references to the runtime's libraries resolve to the copies already loaded.
     */
    @Volatile
    var extractionDir: File? = null
        private set

    fun load() {
        if (ready) return
        synchronized(this) {
            if (ready) return
            val (origin, loadedFiles) = loadRuntime()
            loadedFrom = origin
            // Other callers wait (on the monitor) until the add-ons are registered, so none sees the runtime without
            // them. Ready even when registration throws: the runtime is resident now, and a later call must never
            // extract and load a second copy of it, whatever happens to an optional add-on (#387).
            try {
                registerAddons(loadedFiles)
            } finally {
                ready = true
            }
        }
    }

    /**
     * Loads the runtime; returns its origin and the file names loaded. For `java.library.path`, where the system's
     * linker finds the bridge's dependencies, these are the files of the [linkedBackendModules] only.
     */
    private fun loadRuntime(): Pair<String, List<String>> {
        val explicit = System.getProperty(PATH_PROPERTY)?.takeIf { it.isNotBlank() }
            ?: System.getenv(PATH_ENV)?.takeIf { it.isNotBlank() }
        if (explicit != null) {
            return explicit to loadFromDirectory(File(explicit))
        }
        val platform = platformId()
        val index = javaClass.getResource("$RESOURCE_ROOT/$platform/$INDEX_FILE")
        if (index != null) {
            val names = parseIndex(index.readText())
            loadFromResources(platform, names)
            return "jar:$platform" to names
        }
        System.loadLibrary(JNI_LIBRARY)
        return "java.library.path" to linkedBackendModules(JniRuntimeBridge {}).map(System::mapLibraryName)
    }

    /** Loads every library of [LOAD_ORDER] present in [dir], failing if a required one is missing. */
    fun loadFromDirectory(dir: File): List<String> {
        if (!dir.isDirectory) {
            throw UnsatisfiedLinkError("$PATH_PROPERTY points to '$dir', which is not a directory")
        }
        val files = resolveDirectoryLibraries(dir)
        for (file in files) System.load(file.absolutePath)
        return files.map { it.name }
    }

    // ---- GPU add-ons ------------------------------------------------------------------------------------------

    /** Backend modules that are added on: those not already linked into the runtime (`KGGML_ENABLE_VULKAN` builds). */
    fun addonModules(runtimeFiles: List<String>): List<String> =
        BACKEND_MODULES.filter { module -> runtimeFiles.none { isLibraryFile(it, module) } }

    /**
     * The [BACKEND_MODULES] already registered in the loaded runtime of [bridge], before any add-on: those linked into
     * it. Asks the runtime, initialized just for this; empty when that fails (the caller's own initialization reports it).
     */
    fun linkedBackendModules(bridge: NativeRuntimeBridge): List<String> {
        if (bridge.init() != RuntimeStatus.OK) return emptyList()
        try {
            val linked = bridge.getBackends(BackendKind.COUNT).entries.filter { it.compiled }.map { it.kind }
            return BACKEND_MODULES.filter { MODULE_KINDS[it] in linked }
        } finally {
            val _ = bridge.shutdown() // Releases the reference taken above; nothing to do about a failure.
        }
    }

    /** Whether [fileName] is the shared library `name` (`libname.so[.N]`, `libname[.N].dylib`, `name.dll`). */
    fun isLibraryFile(fileName: String, name: String): Boolean =
        fileName == System.mapLibraryName(name) || fileName == "$name.dll" ||
            fileName.startsWith("lib$name.so") || Regex("""^lib${Regex.escape(name)}(\.\d+)*\.dylib$""").matches(fileName)

    /** What happened to each GPU add-on module at load: `<module>: registered <path>` / `not found` / the failure. */
    @Volatile
    var addonReport: List<String> = emptyList()
        private set

    private fun registerAddons(runtimeFiles: List<String>) {
        val dir = System.getProperty(ADDONS_PATH_PROPERTY)?.takeIf { it.isNotBlank() }
            ?: System.getenv(ADDONS_PATH_ENV)?.takeIf { it.isNotBlank() }
        val platform = platformId()
        val report = mutableListOf<String>()
        val modules = addonModules(runtimeFiles)
        BACKEND_MODULES.filter { it !in modules }.forEach { report += "$it: linked into the runtime" }
        val registered = registerBackendModules(
            modules = modules,
            findLibrary = { module ->
                locateAddon(module, dir?.let(::File), platform, javaClass::getResourceAsStream, report)?.absolutePath
            },
            loadBackend = KggmlRuntimeJni::loadBackend,
            onFailure = { path, status ->
                val reason = "${KggmlRuntimeJni.nativeStatusName(status)}: ${KggmlRuntimeJni.nativeLastError()}"
                report += "$path: not loaded ($reason)"
                System.getLogger("com.donfuldauer.kggml").log(
                    System.Logger.Level.WARNING,
                    "GPU backend add-on $path not loaded ($reason); using the CPU",
                )
            },
        )
        registered.forEach { report += "registered $it" }
        addonReport = report
    }

    /**
     * [findAddon] for registration: a missing add-on, or one that cannot be extracted, is added to [report] (and the
     * latter logged) and returns `null`, so an optional add-on never stops the runtime from loading on the CPU.
     */
    fun locateAddon(
        module: String,
        explicitDir: File?,
        platform: String,
        openResource: (String) -> InputStream?,
        report: MutableList<String>,
    ): File? = try {
        findAddon(module, explicitDir, platform, openResource)
            .also { if (it == null) report += "$module: not found (dir=${explicitDir ?: "-"}, platform=$platform)" }
    } catch (e: UnsatisfiedLinkError) {
        report += "$module: not loaded (${e.message})"
        System.getLogger("com.donfuldauer.kggml").log(
            System.Logger.Level.WARNING,
            "GPU backend add-on $module not loaded (${e.message}); using the CPU",
        )
        null
    }

    /**
     * Locates the add-on library of [module]: in [explicitDir] when set (only there), else bundled at
     * `/kggml/native-addons/<platform>/<module>/<library file>` ([openResource]) and extracted to a private temporary
     * directory. `null` when the add-on is not present.
     */
    fun findAddon(module: String, explicitDir: File?, platform: String, openResource: (String) -> InputStream?): File? {
        val fileName = System.mapLibraryName(module)
        if (explicitDir != null) {
            return File(explicitDir, fileName).takeIf { it.isFile }
        }
        val stream = openResource("$ADDONS_RESOURCE_ROOT/$platform/$module/$fileName") ?: return null
        // The try covers close() too: a stream that fails to close is an add-on that cannot be extracted (#387).
        return try {
            stream.use {
                val dir = Files.createTempDirectory("kggml-addon-").toFile().apply { deleteOnExit() }
                val target = File(dir, fileName)
                Files.copy(it, target.toPath(), StandardCopyOption.REPLACE_EXISTING)
                target.deleteOnExit()
                target
            }
        } catch (e: IOException) {
            throw UnsatisfiedLinkError("Failed to extract '$fileName': ${e.message}").apply { initCause(e) }
        }
    }

    /** The files [loadFromDirectory] would load from [dir], in load order. */
    fun resolveDirectoryLibraries(dir: File): List<File> = LOAD_ORDER.mapNotNull { (name, required) ->
        val file = File(dir, System.mapLibraryName(name))
        when {
            file.isFile -> file
            required -> throw UnsatisfiedLinkError("Required Kggml native library '${file.name}' not found in '$dir'")
            else -> null
        }
    }

    /** Directory each platform's bundled libraries were loaded from: a retry after a failure reuses it. */
    private val resourceDirs = HashMap<String, File>()

    /** Absolute paths of the bundled libraries already loaded: a retry never loads (maps) a second copy of one. */
    private val loadedResources = HashSet<String>()

    /**
     * Extracts the bundled libraries [fileNames] of [platform] ([openResource]) into a private temporary directory and
     * loads them in order with [loadLibrary]; on success that directory becomes [extractionDir]. A retry after a
     * failure that had already loaded some of them reuses that directory and skips those libraries, so the process
     * never holds a second ggml (#285); one that had loaded none extracts afresh.
     */
    @Synchronized
    fun loadFromResources(
        platform: String,
        fileNames: List<String>,
        openResource: (String) -> InputStream? = javaClass::getResourceAsStream,
        loadLibrary: (String) -> Unit = System::load,
    ) {
        if (fileNames.isEmpty()) throw UnsatisfiedLinkError("Empty Kggml native index for platform '$platform'")
        val dir = resourceDirs[platform]
            ?: Files.createTempDirectory("kggml-native-").toFile().apply { deleteOnExit() }
        val pending = fileNames.filter { File(dir, it).absolutePath !in loadedResources }
        val extracted = extractResources(dir, platform, pending, "Kggml", openResource)
        for (file in extracted) {
            loadLibrary(file.absolutePath)
            loadedResources += file.absolutePath
            resourceDirs[platform] = dir
        }
        extractionDir = dir
    }

    /**
     * Copies the bundled files [fileNames] of [platform] (`/kggml/native/<platform>/<name>`, opened with
     * [openResource]) into [dir], each deleted on exit, and returns them in the same order. [owner] names whose
     * libraries they are in the [UnsatisfiedLinkError] thrown when one is missing or cannot be written.
     */
    fun extractResources(
        dir: File,
        platform: String,
        fileNames: List<String>,
        owner: String,
        openResource: (String) -> InputStream?,
    ): List<File> = fileNames.map { name ->
        val target = File(dir, name)
        val stream = openResource("$RESOURCE_ROOT/$platform/$name")
            ?: throw UnsatisfiedLinkError("Bundled $owner native library '$name' missing for '$platform'")
        try {
            stream.use { Files.copy(it, target.toPath(), StandardCopyOption.REPLACE_EXISTING) }
        } catch (e: IOException) {
            throw UnsatisfiedLinkError("Failed to extract '$name': ${e.message}").apply { initCause(e) }
        }
        target.deleteOnExit()
        target
    }

    /** Parses `index.txt`: one file name per line; blank lines and `#` comments are ignored. */
    fun parseIndex(text: String): List<String> = text.lineSequence()
        .map { it.trim() }
        .filter { it.isNotEmpty() && !it.startsWith("#") }
        .onEach { require('/' !in it && '\\' !in it && it != "..") { "Invalid native index entry '$it'" } }
        .toList()

    /** Platform directory name, e.g. `linux-x86_64`, `macos-aarch64`, `windows-x86_64`. */
    fun platformId(
        osName: String = System.getProperty("os.name").orEmpty(),
        osArch: String = System.getProperty("os.arch").orEmpty(),
    ): String {
        val os = osName.lowercase()
        val osPart = when {
            os.startsWith("mac") || os.startsWith("darwin") -> "macos"
            os.startsWith("windows") -> "windows"
            os.startsWith("linux") -> "linux"
            else -> os.replace(' ', '_')
        }
        val archPart = when (osArch.lowercase()) {
            "amd64", "x86_64", "x64" -> "x86_64"
            "aarch64", "arm64" -> "aarch64"
            else -> osArch.lowercase()
        }
        return "$osPart-$archPart"
    }
}

internal actual fun createPlatformRuntimeBridge(): NativeRuntimeBridge =
    JniRuntimeBridge(JvmNativeLibraryLoader::load)
