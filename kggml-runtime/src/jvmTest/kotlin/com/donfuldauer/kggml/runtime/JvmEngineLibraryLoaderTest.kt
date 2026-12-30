package com.donfuldauer.kggml.runtime

import com.donfuldauer.kggml.core.NativeFailureException
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.util.concurrent.Callable
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Lookup rules of [JvmEngineLibraryLoader] for every engine, without real native libraries: system properties,
 * environment variables, `System.load` / `System.loadLibrary`, the shared-runtime load and the jar's resources are
 * faked through the internal constructor, while the library directories are real temporary directories.
 */
class JvmEngineLibraryLoaderTest {
    private val engines = listOf("whisper", "llama", "diffusion")
    private val tempDir: File = Files.createTempDirectory("kggml-engine-loader-test").toFile()

    @AfterTest
    fun cleanUp() {
        tempDir.deleteRecursively()
    }

    /** A loader whose process environment is [properties] / [env], recording every load into [events]. */
    private class Fixture(
        engine: String,
        val properties: MutableMap<String, String> = mutableMapOf(),
        val env: MutableMap<String, String> = mutableMapOf(),
        var runtimeFailure: Throwable? = null,
        /** Fails the load of the library file of this name. */
        var failingLibrary: String? = null,
        /** The fake jar's resources by path (`/kggml/native/<platform>/<name>`). */
        val resources: MutableMap<String, ByteArray> = mutableMapOf(),
        var runtimeExtractionDir: File? = null,
    ) {
        val events: MutableList<String> = mutableListOf()
        val loader = JvmEngineLibraryLoader(
            engine,
            JvmEngineLibraryLoader.Hooks(
                systemProperty = { properties[it] },
                environmentVariable = { env[it] },
                loadLibraryFile = {
                    if (File(it).name == failingLibrary) throw UnsatisfiedLinkError("missing dependency")
                    synchronized(events) { events += "load:$it" }
                },
                loadLibraryByName = { synchronized(events) { events += "loadLibrary:$it" } },
                loadRuntime = {
                    runtimeFailure?.let { throw it }
                    synchronized(events) { events += "runtime" }
                },
                openResource = { path -> resources[path]?.inputStream() },
                platform = { PLATFORM },
                runtimeExtractionDir = { runtimeExtractionDir },
            ),
        )

        /** Bundles [names] (as fake libraries) and an index listing [indexed] (default: [names]) in the fake jar. */
        fun bundle(vararg names: String, indexed: List<String> = names.toList()) {
            val root = "${JvmNativeLibraryLoader.RESOURCE_ROOT}/$PLATFORM"
            for (name in names) resources["$root/$name"] = "not a real library: $name".encodeToByteArray()
            resources["$root/${loader.indexFile}"] = ("# test index\n" + indexed.joinToString("\n")).encodeToByteArray()
        }
    }

    private fun forEachEngine(block: (engine: String, core: String, jni: String) -> Unit) {
        for (engine in engines) block(engine, "kggml_$engine", "kggml_${engine}_jni")
    }

    private fun dir(name: String) = File(tempDir, name).apply { mkdirs() }

    private fun File.withFakeLibraries(vararg names: String) = apply {
        for (name in names) File(this, System.mapLibraryName(name)).writeText("not a real library: $name")
    }

    /**
     * Like [withFakeLibraries], for files that reach the real `System.load`: each one is a truncated ELF header
     * whose only program header declares a non-executable stack (`PT_GNU_STACK`, `PF_R | PF_W`). On Linux HotSpot
     * reads that header before `dlopen` and would otherwise warn that the library "might have disabled stack guard";
     * `dlopen` still rejects the file, as the test expects.
     */
    private fun File.withFakeElfLibraries(vararg names: String) = apply {
        for (name in names) File(this, System.mapLibraryName(name)).writeBytes(fakeElfWithNonExecutableStack())
    }

    private fun fakeElfWithNonExecutableStack(): ByteArray {
        val elf = ByteBuffer.allocate(ELF64_HEADER_SIZE + ELF64_PHDR_SIZE).order(ByteOrder.LITTLE_ENDIAN)
        elf.put(byteArrayOf(0x7f, 'E'.code.toByte(), 'L'.code.toByte(), 'F'.code.toByte(), 2, 1, 1)) // ELF64, LE, v1
        elf.position(16)
        elf.putShort(3) // e_type: ET_DYN
        elf.putShort(62) // e_machine: EM_X86_64 (HotSpot's stack check does not look at it)
        elf.putInt(1) // e_version
        elf.putLong(0) // e_entry
        elf.putLong(ELF64_HEADER_SIZE.toLong()) // e_phoff
        elf.putLong(0) // e_shoff
        elf.putInt(0) // e_flags
        elf.putShort(ELF64_HEADER_SIZE.toShort()) // e_ehsize
        elf.putShort(ELF64_PHDR_SIZE.toShort()) // e_phentsize
        elf.putShort(1) // e_phnum
        elf.position(ELF64_HEADER_SIZE)
        elf.putInt(PT_GNU_STACK)
        elf.putInt(PF_R or PF_W) // p_flags: readable + writable, not executable
        return elf.array()
    }

    private fun File.lib(name: String) = File(this, System.mapLibraryName(name))

    private fun loadEvent(dir: File, name: String) = "load:${dir.lib(name).absolutePath}"

    @Test
    fun namesAreDerivedFromTheEngine() = forEachEngine { engine, core, jni ->
        val loader = JvmEngineLibraryLoader(engine)
        assertEquals("kggml.$engine.native.path", loader.pathProperty)
        assertEquals("KGGML_${engine.uppercase()}_NATIVE_PATH", loader.pathEnv)
        assertEquals(jni, loader.jniLibrary)
        // The engine library is loaded before the JNI bridge that links against it.
        assertEquals(listOf(core, jni), loader.loadOrder)
        assertEquals("index-$engine.txt", loader.indexFile)
        assertNull(loader.origin)
        assertEquals("kggml.native.path", JvmEngineLibraryLoader.RUNTIME_PATH_PROPERTY)
    }

    @Test
    fun blankOrSpacedEngineNamesAreRejected() {
        for (name in listOf("", " ", "who sper")) {
            assertFailsWith<IllegalArgumentException> { JvmEngineLibraryLoader(name) }
        }
    }

    @Test
    fun resolveDirectoryLibrariesReturnsHostLibraryFilesInLoadOrder() = forEachEngine { engine, core, jni ->
        val libs = dir("$engine-libs").withFakeLibraries(jni, core)
        assertEquals(listOf(libs.lib(core), libs.lib(jni)), JvmEngineLibraryLoader(engine).resolveDirectoryLibraries(libs))
    }

    @Test
    fun resolveDirectoryLibrariesRequiresEveryLibrary() = forEachEngine { engine, core, jni ->
        val onlyCore = dir("$engine-core").withFakeLibraries(core)
        val e = assertFailsWith<UnsatisfiedLinkError> { JvmEngineLibraryLoader(engine).resolveDirectoryLibraries(onlyCore) }
        assertEquals("Required Kggml $engine library '${System.mapLibraryName(jni)}' not found in '$onlyCore'", e.message)
        val onlyJni = dir("$engine-jni").withFakeLibraries(jni)
        val e2 = assertFailsWith<UnsatisfiedLinkError> { JvmEngineLibraryLoader(engine).resolveDirectoryLibraries(onlyJni) }
        assertEquals("Required Kggml $engine library '${System.mapLibraryName(core)}' not found in '$onlyJni'", e2.message)
    }

    @Test
    fun loadFromDirectoryRejectsANonDirectory() = forEachEngine { engine, _, _ ->
        val file = File(tempDir, "$engine-plain-file").apply { writeText("") }
        val fixture = Fixture(engine)
        val e = assertFailsWith<UnsatisfiedLinkError> { fixture.loader.loadFromDirectory(file) }
        assertEquals("'$file' is not a directory", e.message)
        assertEquals(emptyList(), fixture.events)
    }

    @Test
    fun loadFromDirectoryLoadsTheEngineLibraryFirst() = forEachEngine { engine, core, jni ->
        val libs = dir("$engine-libs").withFakeLibraries(core, jni)
        val fixture = Fixture(engine)
        fixture.loader.loadFromDirectory(libs)
        assertEquals(listOf(loadEvent(libs, core), loadEvent(libs, jni)), fixture.events)
    }

    @Test
    fun loadFromDirectoryWithTheRealSystemLoadTriesTheEngineLibraryFirst() = forEachEngine { engine, core, jni ->
        // A bare ELF header is not a library: the JVM reports `<canonical path>: <reason>` for the first file it tried.
        val libs = dir("$engine-real").withFakeElfLibraries(core, jni)
        val e = assertFailsWith<UnsatisfiedLinkError> { JvmEngineLibraryLoader(engine).loadFromDirectory(libs) }
        assertEquals(libs.lib(core).canonicalPath, e.message!!.substringBefore(": "))
    }

    @Test
    fun explicitDirectoryTakesPrecedenceOverTheRuntimeDirectory() = forEachEngine { engine, core, jni ->
        val runtimeDir = dir("$engine-runtime").withFakeLibraries(core, jni)
        val explicit = File(tempDir, "$engine-missing-explicit-dir")
        val fixture = Fixture(engine)
        fixture.properties[JvmEngineLibraryLoader.RUNTIME_PATH_PROPERTY] = runtimeDir.path
        fixture.properties[fixture.loader.pathProperty] = explicit.path
        val e = assertFailsWith<UnsatisfiedLinkError> { fixture.loader.loadOnce() }
        assertEquals("'$explicit' is not a directory", e.message)
        assertEquals(emptyList(), fixture.events)
    }

    @Test
    fun explicitDirectoryIsLoadedFrom() = forEachEngine { engine, core, jni ->
        val explicit = dir("$engine-explicit").withFakeLibraries(core, jni)
        val fixture = Fixture(engine)
        fixture.properties[fixture.loader.pathProperty] = explicit.path
        assertEquals(explicit.path, fixture.loader.loadOnce())
        assertEquals(listOf(loadEvent(explicit, core), loadEvent(explicit, jni)), fixture.events)
    }

    @Test
    fun environmentVariableIsUsedWhenThePropertyIsUnsetOrBlank() = forEachEngine { engine, core, jni ->
        val fromEnv = dir("$engine-env").withFakeLibraries(core, jni)
        for (property in listOf(null, "", "  ")) {
            val fixture = Fixture(engine)
            if (property != null) fixture.properties[fixture.loader.pathProperty] = property
            fixture.env[fixture.loader.pathEnv] = fromEnv.path
            assertEquals(fromEnv.path, fixture.loader.loadOnce())
            assertEquals(listOf(loadEvent(fromEnv, core), loadEvent(fromEnv, jni)), fixture.events)
        }
    }

    @Test
    fun propertyTakesPrecedenceOverTheEnvironmentVariable() = forEachEngine { engine, core, jni ->
        val fromProperty = dir("$engine-property").withFakeLibraries(core, jni)
        val fixture = Fixture(engine)
        fixture.properties[fixture.loader.pathProperty] = fromProperty.path
        fixture.env[fixture.loader.pathEnv] = dir("$engine-env").withFakeLibraries(core, jni).path
        assertEquals(fromProperty.path, fixture.loader.loadOnce())
        assertEquals(listOf(loadEvent(fromProperty, core), loadEvent(fromProperty, jni)), fixture.events)
    }

    @Test
    fun explicitPathIsThePropertyElseTheEnvironmentVariable() = forEachEngine { engine, _, _ ->
        // Add-ons look next to their engine's libraries through this, so it must follow the engine's own lookup.
        val fixture = Fixture(engine)
        assertNull(fixture.loader.explicitPath())
        fixture.properties[fixture.loader.pathProperty] = "  "
        fixture.env[fixture.loader.pathEnv] = ""
        assertNull(fixture.loader.explicitPath())
        fixture.env[fixture.loader.pathEnv] = "/from/env"
        assertEquals("/from/env", fixture.loader.explicitPath())
        fixture.properties[fixture.loader.pathProperty] = "/from/property"
        assertEquals("/from/property", fixture.loader.explicitPath())
    }

    @Test
    fun blankExplicitDirectoryFallsBackToTheRuntimeDirectory() = forEachEngine { engine, core, jni ->
        val runtimeDir = dir("$engine-runtime").withFakeLibraries(core, jni)
        val fixture = Fixture(engine)
        fixture.properties[fixture.loader.pathProperty] = "  "
        fixture.env[fixture.loader.pathEnv] = ""
        fixture.properties[JvmEngineLibraryLoader.RUNTIME_PATH_PROPERTY] = runtimeDir.path
        assertEquals(runtimeDir.path, fixture.loader.loadOnce())
        assertEquals(listOf(loadEvent(runtimeDir, core), loadEvent(runtimeDir, jni)), fixture.events)
    }

    @Test
    fun runtimeDirectoryIsReadFromTheEnvironmentVariableWhenThePropertyIsUnsetOrBlank() =
        forEachEngine { engine, core, jni ->
            // Same lookup as the runtime's own loader: `kggml.native.path`, else `KGGML_NATIVE_PATH`.
            val runtimeDir = dir("$engine-runtime-env").withFakeLibraries(core, jni)
            for (property in listOf(null, "", "  ")) {
                val fixture = Fixture(engine)
                if (property != null) fixture.properties[JvmEngineLibraryLoader.RUNTIME_PATH_PROPERTY] = property
                fixture.env[JvmNativeLibraryLoader.PATH_ENV] = runtimeDir.path
                assertEquals(runtimeDir.path, fixture.loader.loadOnce())
                assertEquals(listOf(loadEvent(runtimeDir, core), loadEvent(runtimeDir, jni)), fixture.events)
            }
        }

    @Test
    fun runtimeDirectoryPropertyTakesPrecedenceOverTheEnvironmentVariable() = forEachEngine { engine, core, jni ->
        val fromProperty = dir("$engine-runtime-property").withFakeLibraries(core, jni)
        val fixture = Fixture(engine)
        fixture.properties[JvmEngineLibraryLoader.RUNTIME_PATH_PROPERTY] = fromProperty.path
        fixture.env[JvmNativeLibraryLoader.PATH_ENV] = dir("$engine-runtime-env").withFakeLibraries(core, jni).path
        assertEquals(fromProperty.path, fixture.loader.loadOnce())
        assertEquals(listOf(loadEvent(fromProperty, core), loadEvent(fromProperty, jni)), fixture.events)
    }

    @Test
    fun runtimeDirectoryWithTheJniBridgeMustAlsoHoldTheEngineLibrary() = forEachEngine { engine, core, jni ->
        val runtimeDir = dir("$engine-runtime").withFakeLibraries(jni)
        val fixture = Fixture(engine)
        fixture.properties[JvmEngineLibraryLoader.RUNTIME_PATH_PROPERTY] = runtimeDir.path
        val e = assertFailsWith<UnsatisfiedLinkError> { fixture.loader.loadOnce() }
        assertEquals("Required Kggml $engine library '${System.mapLibraryName(core)}' not found in '$runtimeDir'", e.message)
    }

    @Test
    fun runtimeDirectoryWithoutTheJniBridgeIsSkippedForJavaLibraryPath() = forEachEngine { engine, core, jni ->
        // The runtime build tree holds only the shared ggml runtime: the engine is looked up on java.library.path.
        val runtimeDir = dir("$engine-runtime").withFakeLibraries(core, "kggml_runtime_jni")
        val fixture = Fixture(engine)
        fixture.properties[JvmEngineLibraryLoader.RUNTIME_PATH_PROPERTY] = runtimeDir.path
        assertEquals("java.library.path", fixture.loader.loadOnce())
        assertEquals(listOf("loadLibrary:$jni"), fixture.events)
    }

    @Test
    fun withoutAnyDirectoryTheJniBridgeIsLoadedFromJavaLibraryPath() = forEachEngine { engine, _, jni ->
        val fixture = Fixture(engine)
        fixture.properties[JvmEngineLibraryLoader.RUNTIME_PATH_PROPERTY] = " "
        assertEquals("java.library.path", fixture.loader.loadOnce())
        assertEquals(listOf("loadLibrary:$jni"), fixture.events)
    }

    @Test
    fun loadLoadsTheRuntimeFirstRecordsTheOriginAndIsIdempotent() = forEachEngine { engine, core, jni ->
        val explicit = dir("$engine-explicit").withFakeLibraries(core, jni)
        val fixture = Fixture(engine)
        fixture.properties[fixture.loader.pathProperty] = explicit.path
        fixture.loader.load()
        fixture.loader.load()
        assertEquals(explicit.path, fixture.loader.origin)
        assertEquals(listOf("runtime", loadEvent(explicit, core), loadEvent(explicit, jni)), fixture.events)
    }

    @Test
    fun loadFailsWithTheRuntimeErrorBeforeLookingForEngineLibraries() = forEachEngine { engine, core, jni ->
        val explicit = dir("$engine-explicit").withFakeLibraries(core, jni)
        val fixture = Fixture(engine, runtimeFailure = NativeFailureException(message = "Failed to load the Kggml native runtime"))
        fixture.properties[fixture.loader.pathProperty] = explicit.path
        assertFailsWith<NativeFailureException> { fixture.loader.load() }
        assertNull(fixture.loader.origin)
        assertEquals(emptyList(), fixture.events)
        // Nothing is cached on failure: a later load retries once the runtime is available.
        fixture.runtimeFailure = null
        fixture.loader.load()
        assertEquals(explicit.path, fixture.loader.origin)
    }

    @Test
    fun aFailedEngineLookupLeavesTheLoaderUnloaded() = forEachEngine { engine, _, _ ->
        val fixture = Fixture(engine)
        fixture.properties[fixture.loader.pathProperty] = File(tempDir, "$engine-missing").path
        assertFailsWith<UnsatisfiedLinkError> { fixture.loader.load() }
        assertNull(fixture.loader.origin)
    }

    @Test
    fun concurrentLoadsLoadOnce() = forEachEngine { engine, _, jni ->
        val fixture = Fixture(engine)
        val threads = 8
        val start = CountDownLatch(1)
        val pool = Executors.newFixedThreadPool(threads)
        try {
            val futures = List(threads) {
                pool.submit(
                    Callable {
                        start.await()
                        fixture.loader.load()
                    },
                )
            }
            start.countDown()
            futures.forEach { it.get(10, TimeUnit.SECONDS) }
        } finally {
            pool.shutdownNow()
        }
        assertEquals(listOf("runtime", "loadLibrary:$jni"), fixture.events)
        assertEquals("java.library.path", fixture.loader.origin)
    }

    @Test
    fun bundledLibrariesAreExtractedNextToTheRuntimeAndLoadedInIndexOrder() = forEachEngine { engine, core, jni ->
        val runtimeDir = dir("$engine-runtime-extracted")
        val fixture = Fixture(engine, runtimeExtractionDir = runtimeDir)
        val coreFile = System.mapLibraryName(core)
        val jniFile = System.mapLibraryName(jni)
        fixture.bundle(coreFile, jniFile)
        assertEquals("jar:$PLATFORM", fixture.loader.loadOnce())
        assertEquals(listOf(loadEvent(runtimeDir, core), loadEvent(runtimeDir, jni)), fixture.events)
        assertEquals("not a real library: $coreFile", runtimeDir.lib(core).readText())
    }

    @Test
    fun bundledLibrariesGetTheirOwnDirectoryWhenTheRuntimeWasNotExtracted() = forEachEngine { engine, core, jni ->
        val fixture = Fixture(engine)
        fixture.bundle(System.mapLibraryName(core), System.mapLibraryName(jni))
        assertEquals("jar:$PLATFORM", fixture.loader.loadOnce())
        assertEquals(2, fixture.events.size)
        val loaded = fixture.events.map { File(it.removePrefix("load:")) }
        assertEquals(listOf(System.mapLibraryName(core), System.mapLibraryName(jni)), loaded.map { it.name })
        assertEquals(1, loaded.map { it.parentFile }.distinct().size)
        assertTrue(loaded.all { it.isFile }, "extracted: $loaded")
        loaded.first().parentFile.deleteRecursively()
    }

    @Test
    fun explicitAndRuntimeDirectoriesTakePrecedenceOverTheJar() = forEachEngine { engine, core, jni ->
        val explicit = dir("$engine-explicit").withFakeLibraries(core, jni)
        val fixture = Fixture(engine, runtimeExtractionDir = dir("$engine-unused"))
        fixture.bundle(System.mapLibraryName(core), System.mapLibraryName(jni))
        fixture.properties[fixture.loader.pathProperty] = explicit.path
        assertEquals(explicit.path, fixture.loader.loadOnce())

        val runtimeDir = dir("$engine-runtime").withFakeLibraries(core, jni)
        val fromRuntimeDir = Fixture(engine, runtimeExtractionDir = dir("$engine-unused"))
        fromRuntimeDir.bundle(System.mapLibraryName(core), System.mapLibraryName(jni))
        fromRuntimeDir.properties[JvmEngineLibraryLoader.RUNTIME_PATH_PROPERTY] = runtimeDir.path
        assertEquals(runtimeDir.path, fromRuntimeDir.loader.loadOnce())
        assertEquals(emptyList(), dir("$engine-unused").list().orEmpty().toList())
    }

    @Test
    fun anEmptyBundledIndexIsAnError() = forEachEngine { engine, _, _ ->
        val fixture = Fixture(engine, runtimeExtractionDir = dir("$engine-runtime-extracted"))
        fixture.bundle()
        val e = assertFailsWith<UnsatisfiedLinkError> { fixture.loader.loadOnce() }
        assertEquals("Empty Kggml $engine native index for platform '$PLATFORM'", e.message)
        assertEquals(emptyList(), fixture.events)
    }

    @Test
    fun aBundledLibraryMissingFromTheJarIsAnError() = forEachEngine { engine, core, jni ->
        val fixture = Fixture(engine, runtimeExtractionDir = dir("$engine-runtime-extracted"))
        val jniFile = System.mapLibraryName(jni)
        fixture.bundle(System.mapLibraryName(core), indexed = listOf(System.mapLibraryName(core), jniFile))
        val e = assertFailsWith<UnsatisfiedLinkError> { fixture.loader.loadOnce() }
        assertEquals("Bundled Kggml $engine native library '$jniFile' missing for '$PLATFORM'", e.message)
        assertEquals(emptyList(), fixture.events)
    }

    @Test
    fun aRetryNeitherReplacesNorReloadsTheLibrariesAlreadyLoaded() = forEachEngine { engine, core, jni ->
        val coreFile = System.mapLibraryName(core)
        val jniFile = System.mapLibraryName(jni)
        for (runtimeDir in listOf(dir("$engine-runtime-extracted"), null)) {
            val fixture = Fixture(engine, failingLibrary = jniFile, runtimeExtractionDir = runtimeDir)
            fixture.bundle(coreFile, jniFile)
            val first = assertFailsWith<UnsatisfiedLinkError> { fixture.loader.load() }
            val loadedCore = File(fixture.events.single { it.startsWith("load:") }.removePrefix("load:"))
            // Windows refuses to replace a loaded DLL, which hid the reason of the failure (#525).
            loadedCore.writeText("loaded")
            val second = assertFailsWith<UnsatisfiedLinkError> { fixture.loader.load() }
            assertEquals(first.message, second.message)
            assertEquals("loaded", loadedCore.readText(), "the loaded library is not extracted again")
            fixture.failingLibrary = null
            fixture.loader.load()
            val loads = fixture.events.filter { it.startsWith("load:") }
            assertEquals(listOf("load:$loadedCore", loadEvent(loadedCore.parentFile, jni)), loads)
            assertEquals("jar:$PLATFORM", fixture.loader.origin)
            if (runtimeDir == null) loadedCore.parentFile.deleteRecursively()
        }
    }

    @Test
    fun aBundledIndexEntryWithAPathIsRejected() = forEachEngine { engine, _, _ ->
        val fixture = Fixture(engine, runtimeExtractionDir = dir("$engine-runtime-extracted"))
        fixture.bundle(indexed = listOf("../escape.so"))
        assertFailsWith<IllegalArgumentException> { fixture.loader.loadOnce() }
        assertEquals(emptyList(), fixture.events)
    }

    @Test
    fun anotherPlatformsBundleFallsBackToJavaLibraryPath() = forEachEngine { engine, core, jni ->
        val fixture = Fixture(engine)
        val other = "${JvmNativeLibraryLoader.RESOURCE_ROOT}/other-platform"
        fixture.resources["$other/${fixture.loader.indexFile}"] = System.mapLibraryName(core).encodeToByteArray()
        assertEquals("java.library.path", fixture.loader.loadOnce())
        assertEquals(listOf("loadLibrary:$jni"), fixture.events)
    }

    private companion object {
        const val PLATFORM = "test-platform"
        const val ELF64_HEADER_SIZE = 64
        const val ELF64_PHDR_SIZE = 56
        const val PT_GNU_STACK = 0x6474e551
        const val PF_W = 2
        const val PF_R = 4
    }
}
