package com.donfuldauer.kggml.runtime

import com.donfuldauer.kggml.core.InternalKggmlApi
import java.io.File
import java.io.InputStream

/**
 * Loads the native libraries of one Kggml engine module (`kggml_<engine>` and its JNI bridge `kggml_<engine>_jni`)
 * on JVM Desktop. Shared by the engine modules; not part of the public API ([InternalKggmlApi]).
 *
 * The shared ggml runtime is loaded first through [KggmlRuntime] (see its loader for lookup rules), so that
 * `libkggml_<engine>`'s dynamic dependencies are already resident. Then, in order:
 *
 * 1. **Explicit directory** — the [pathProperty] system property (`kggml.<engine>.native.path`), or the [pathEnv]
 *    environment variable (`KGGML_<ENGINE>_NATIVE_PATH`), naming a directory with every library of [loadOrder]
 *    (e.g. `build/native-<engine>/lib`).
 * 2. **Runtime directory** — the `kggml.native.path` directory ([RUNTIME_PATH_PROPERTY]), or the `KGGML_NATIVE_PATH`
 *    environment variable when the property is unset or blank (as for the runtime itself), when it also contains
 *    [jniLibrary].
 * 3. **Bundled in the engine jar** (issue #389) — `/kggml/native/<platform>/`[indexFile] lists the engine's bundled
 *    libraries in load order, next to the runtime's own `index.txt` in the same directory layout. They are extracted
 *    into the directory the runtime was extracted to (so the engine library's `$ORIGIN` / `@loader_path` references
 *    to `libggml` and `libkggml_runtime` name the copies already loaded), or into a private temporary directory when
 *    the runtime came from elsewhere, and loaded from there.
 * 4. **`java.library.path`** — `System.loadLibrary(jniLibrary)`.
 *
 * [load] is thread-safe and loads at most once per loader; keep one instance per engine.
 */
@InternalKggmlApi
public class JvmEngineLibraryLoader internal constructor(private val engine: String, private val hooks: Hooks) {
    /**
     * What the loader reads from and does to the process, replaceable in tests: system properties, environment
     * variables, `System.load` / `System.loadLibrary`, the shared-runtime load, the bundled resources, the platform id
     * and the directory the runtime was extracted to.
     */
    internal data class Hooks(
        val systemProperty: (String) -> String?,
        val environmentVariable: (String) -> String?,
        val loadLibraryFile: (String) -> Unit,
        val loadLibraryByName: (String) -> Unit,
        val loadRuntime: () -> Unit,
        val openResource: (String) -> InputStream?,
        val platform: () -> String,
        val runtimeExtractionDir: () -> File?,
    )

    /**
     * Creates the loader of the engine named [engine] (`"whisper"`, `"llama"` or `"diffusion"`), which determines
     * every library, property and environment variable name. Bundled libraries are looked up through the class loader
     * of [resourceAnchor]: pass a class of the engine module, so its jar is found even when it is not on the class
     * loader of `:kggml-runtime`.
     */
    public constructor(engine: String, resourceAnchor: Class<*>) : this(
        engine,
        Hooks(
            systemProperty = System::getProperty,
            environmentVariable = System::getenv,
            loadLibraryFile = System::load,
            loadLibraryByName = System::loadLibrary,
            // Loads the shared ggml runtime (throws NativeFailureException if it cannot).
            loadRuntime = { KggmlRuntime.info() },
            openResource = resourceAnchor::getResourceAsStream,
            platform = { JvmNativeLibraryLoader.platformId() },
            runtimeExtractionDir = { JvmNativeLibraryLoader.extractionDir },
        ),
    )

    /**
     * Creates the loader of the engine named [engine], looking bundled libraries up through the class loader of
     * `:kggml-runtime`.
     */
    public constructor(engine: String) : this(engine, JvmEngineLibraryLoader::class.java)

    init {
        require(engine.isNotBlank() && engine.none(Char::isWhitespace)) { "Invalid engine name '$engine'" }
    }

    /** System property naming an explicit directory with the engine libraries: `kggml.<engine>.native.path`. */
    public val pathProperty: String = "kggml.$engine.native.path"

    /** Environment variable used when [pathProperty] is unset or blank: `KGGML_<ENGINE>_NATIVE_PATH`. */
    public val pathEnv: String = "KGGML_${engine.uppercase()}_NATIVE_PATH"

    /** Base name of the engine's JNI bridge library: `kggml_<engine>_jni`. */
    public val jniLibrary: String = "kggml_${engine}_jni"

    /** Library base names in load order: the engine library, then the JNI bridge that links against it. */
    public val loadOrder: List<String> = listOf("kggml_$engine", jniLibrary)

    /**
     * Name of the engine's load-order index in `/kggml/native/<platform>/` of its jar: `index-<engine>.txt` (the
     * runtime's own is `index.txt`, so both can share the directory layout without one jar's index hiding another's).
     */
    public val indexFile: String = "index-$engine.txt"

    @Volatile
    private var loadedFrom: String? = null

    /** Directory the bundled libraries were loaded from, once one was: a retry after a failure reuses it. */
    private var resourceDir: File? = null

    /** Bundled file names already loaded: a retry neither replaces (Windows locks a loaded DLL) nor loads them again. */
    private val loadedResources = HashSet<String>()

    /**
     * Human-readable origin of the loaded libraries (a directory, `jar:<platform>` or `java.library.path`); `null`
     * until [load].
     */
    public val origin: String?
        get() = loadedFrom

    /**
     * Loads the shared runtime and then the engine libraries, once. Throws the runtime's `NativeFailureException`
     * when the runtime cannot be loaded, or [UnsatisfiedLinkError] when the engine libraries cannot.
     */
    public fun load() {
        if (loadedFrom != null) return
        synchronized(this) {
            if (loadedFrom != null) return
            hooks.loadRuntime()
            loadedFrom = loadOnce()
        }
    }

    /**
     * The engine's explicit native directory: [pathProperty], or [pathEnv] when the property is unset or blank; `null`
     * when neither is set. An add-on asks its engine's loader for it, since a host build tree holds both.
     */
    public fun explicitPath(): String? = hooks.systemProperty(pathProperty)?.takeIf { it.isNotBlank() }
        ?: hooks.environmentVariable(pathEnv)?.takeIf { it.isNotBlank() }

    /** Looks the engine libraries up (without loading the runtime) and returns where they were loaded from. */
    internal fun loadOnce(): String {
        val explicit = explicitPath()
        val runtimeDir = if (explicit == null) {
            // Same lookup as the runtime's own loader: the property, else its environment variable.
            val runtimePath = hooks.systemProperty(RUNTIME_PATH_PROPERTY)?.takeIf { it.isNotBlank() }
                ?: hooks.environmentVariable(JvmNativeLibraryLoader.PATH_ENV)?.takeIf { it.isNotBlank() }
            runtimePath?.let(::File)
                ?.takeIf { File(it, System.mapLibraryName(jniLibrary)).isFile }
        } else {
            null
        }
        return when {
            explicit != null -> explicit.also { loadFromDirectory(File(it)) }
            runtimeDir != null -> runtimeDir.path.also { loadFromDirectory(runtimeDir) }
            else -> loadFromJar() ?: "java.library.path".also { hooks.loadLibraryByName(jniLibrary) }
        }
    }

    /**
     * Extracts and loads the libraries bundled for this platform ([indexFile]); returns `jar:<platform>`, or `null`
     * when the jar has none for it. A retry after a failure continues with the libraries not loaded yet, so it reports
     * why that one fails instead of failing on the ones already loaded (#525).
     */
    private fun loadFromJar(): String? {
        val platform = hooks.platform()
        val root = JvmNativeLibraryLoader.RESOURCE_ROOT
        val index = hooks.openResource("$root/$platform/$indexFile")
            ?.use { it.readBytes().decodeToString() }
            ?: return null
        val names = JvmNativeLibraryLoader.parseIndex(index)
        if (names.isEmpty()) throw UnsatisfiedLinkError("Empty Kggml $engine native index for platform '$platform'")
        val dir = resourceDir
            ?: hooks.runtimeExtractionDir()?.takeIf { it.isDirectory }
            ?: NativeTempDirs.create("kggml-$engine-native-")
        val pending = names.filter { it !in loadedResources }
        val files = JvmNativeLibraryLoader.extractResources(dir, platform, pending, "Kggml $engine", hooks.openResource)
        for (file in files) {
            hooks.loadLibraryFile(file.absolutePath)
            loadedResources += file.name
            resourceDir = dir
        }
        return "jar:$platform"
    }

    /** Loads every library of [loadOrder] from [dir], throwing [UnsatisfiedLinkError] if one is missing. */
    public fun loadFromDirectory(dir: File) {
        if (!dir.isDirectory) throw UnsatisfiedLinkError("'$dir' is not a directory")
        for (file in resolveDirectoryLibraries(dir)) hooks.loadLibraryFile(file.absolutePath)
    }

    /**
     * Returns the host library file of every name in [loadOrder] inside [dir], in load order, throwing
     * [UnsatisfiedLinkError] for the first one that is missing.
     */
    public fun resolveDirectoryLibraries(dir: File): List<File> = loadOrder.map { name ->
        File(dir, System.mapLibraryName(name)).also {
            if (!it.isFile) throw UnsatisfiedLinkError("Required Kggml $engine library '${it.name}' not found in '$dir'")
        }
    }

    /**
     * Constants shared by every engine loader. Annotated on its own because the JVM ABI dump lists the companion as a
     * separate class (`JvmEngineLibraryLoader$Companion`), which the class-level annotation does not filter out.
     */
    @InternalKggmlApi
    public companion object {
        /** System property naming the shared runtime's directory, also searched for the engine libraries. */
        public const val RUNTIME_PATH_PROPERTY: String = "kggml.native.path"
    }
}
