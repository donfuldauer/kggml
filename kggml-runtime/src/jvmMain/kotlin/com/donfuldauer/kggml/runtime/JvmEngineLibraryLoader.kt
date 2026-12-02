package com.donfuldauer.kggml.runtime

import com.donfuldauer.kggml.core.InternalKggmlApi
import java.io.File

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
 * 2. **Runtime directory** — the `kggml.native.path` directory ([RUNTIME_PATH_PROPERTY]), when it also contains
 *    [jniLibrary].
 * 3. **`java.library.path`** — `System.loadLibrary(jniLibrary)`.
 *
 * [load] is thread-safe and loads at most once per loader; keep one instance per engine.
 */
@InternalKggmlApi
public class JvmEngineLibraryLoader internal constructor(
    private val engine: String,
    private val systemProperty: (String) -> String?,
    private val environmentVariable: (String) -> String?,
    private val loadLibraryFile: (String) -> Unit,
    private val loadLibraryByName: (String) -> Unit,
    private val loadRuntime: () -> Unit,
) {
    /**
     * Creates the loader of the engine named [engine] (`"whisper"`, `"llama"` or `"diffusion"`), which determines
     * every library, property and environment variable name.
     */
    public constructor(engine: String) : this(
        engine = engine,
        systemProperty = System::getProperty,
        environmentVariable = System::getenv,
        loadLibraryFile = System::load,
        loadLibraryByName = System::loadLibrary,
        // Loads the shared ggml runtime (throws NativeFailureException if it cannot).
        loadRuntime = { KggmlRuntime.info() },
    )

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

    @Volatile
    private var loadedFrom: String? = null

    /** Human-readable origin of the loaded libraries (a directory or `java.library.path`); `null` until [load]. */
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
            loadRuntime()
            loadedFrom = loadOnce()
        }
    }

    /** Looks the engine libraries up (without loading the runtime) and returns where they were loaded from. */
    internal fun loadOnce(): String {
        val explicit = systemProperty(pathProperty)?.takeIf { it.isNotBlank() }
            ?: environmentVariable(pathEnv)?.takeIf { it.isNotBlank() }
        val runtimeDir = if (explicit == null) {
            systemProperty(RUNTIME_PATH_PROPERTY)?.takeIf { it.isNotBlank() }?.let(::File)
                ?.takeIf { File(it, System.mapLibraryName(jniLibrary)).isFile }
        } else {
            null
        }
        return when {
            explicit != null -> explicit.also { loadFromDirectory(File(it)) }
            runtimeDir != null -> runtimeDir.path.also { loadFromDirectory(runtimeDir) }
            else -> "java.library.path".also { loadLibraryByName(jniLibrary) }
        }
    }

    /** Loads every library of [loadOrder] from [dir], throwing [UnsatisfiedLinkError] if one is missing. */
    public fun loadFromDirectory(dir: File) {
        if (!dir.isDirectory) throw UnsatisfiedLinkError("'$dir' is not a directory")
        for (file in resolveDirectoryLibraries(dir)) loadLibraryFile(file.absolutePath)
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
