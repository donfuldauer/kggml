package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InferenceCancelledException
import com.donfuldauer.kggml.core.OutOfMemoryException
import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.testing.ConcurrentLog
import com.donfuldauer.kggml.testing.NativeHold
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

class WhisperBackgroundFallbackTest {
    private val available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL)
    private val metal = BackendConfig(backend = ComputeBackend.GPU_METAL, cpuThreads = 2, useFlashAttention = true)

    @Test
    fun backgroundSwitchesToCpuOnlyAndForegroundRestores() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)

        fallback.onEnterBackground()
        // Wait for the CPU model to be adopted, not just for the GPU model to be freed: freeing publishes
        // usesGpu = false before the CPU reload has finished.
        awaitCondition { engine.runsLoadedCpuModel }
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertEquals(WhisperBackendKind.CPU, bridge.inits.items.last().backendKind)
        // Threads and flash attention are kept; only the backend changes.
        assertEquals(WhisperBackgroundFallback.cpuFallbackOf(metal), engine.backendConfig)
        assertEquals(2, engine.backendConfig.cpuThreads)
        assertTrue(fallback.isFallbackActive)

        fallback.onEnterForeground()
        awaitCondition { engine.usesGpu }
        assertEquals(metal, engine.backendConfig)
        assertEquals(ComputeBackend.GPU_METAL, engine.activeBackend)
        awaitCondition { !fallback.isFallbackActive }

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun cpuEngineIsLeftAlone() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, BackendConfig.CPU, available)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        fallback.onEnterBackground()
        fallback.onEnterForeground()
        delay(50)
        withContext(Dispatchers.Default) { delay(50) }
        assertEquals(1, bridge.inits.items.size)
        assertFalse(fallback.isFallbackActive)
        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun runningGpuTranscriptionIsAbortedOnBackground() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        bridge.gate.blocking = true
        val running = async(Dispatchers.Default) { runCatching { engine.transcribe(FloatArray(16_000)) } }
        awaitCondition { bridge.gate.entered == 1 }

        fallback.onEnterBackground()
        assertIs<InferenceCancelledException>(running.await().exceptionOrNull())
        awaitCondition { !engine.usesGpu }
        bridge.gate.blocking = false
        assertEquals(ComputeBackend.CPU_ONLY, engine.transcribe(FloatArray(16_000)).backend)

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun cpuOnlySpeechDetectionSurvivesTheBackground() = runTest {
        val hold = NativeHold()
        val fake = FakeWhisperBridge()
        val bridge = object : NativeWhisperBridge by fake {
            override fun vadDetectSpeech(vad: Long, samples: FloatArray, count: Int, params: RawVadParams): RawRegionsResult {
                hold.hold()
                return fake.vadDetectSpeech(vad, samples, count, params)
            }
        }
        val engine = openTestEngine(bridge, metal, available, WhisperEngineOptions(vadModelPath = "/models/vad.bin"))
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        val running = async(Dispatchers.Default) { runCatching { engine.detectSpeech(FloatArray(16_000)) } }
        awaitCondition { hold.isHeld }

        fallback.onEnterBackground()
        hold.release()
        assertNull(running.await().exceptionOrNull())
        awaitCondition { engine.runsLoadedCpuModel }

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun aGpuReloadQueuedBeforeTheBackgroundIsFollowedByTheCpuReload() = runTest {
        val hold = NativeHold()
        val fake = FakeWhisperBridge()
        val bridge = object : NativeWhisperBridge by fake {
            override fun transcribe(handle: Long, samples: FloatArray, count: Int, params: RawTranscribeParams): Int {
                hold.hold()
                return fake.transcribe(handle, samples, count, params)
            }
        }
        val engine = openTestEngine(bridge, BackendConfig.CPU, available)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        val running = async(Dispatchers.Default) { engine.transcribe(FloatArray(16_000)) }
        awaitCondition { hold.isHeld }
        val reload = async(Dispatchers.Default, CoroutineStart.UNDISPATCHED) { engine.reinitialize(metal) } // now queued

        fallback.onEnterBackground()
        withContext(Dispatchers.Default) { delay(50) } // the transition is applied while the reload is still queued
        hold.release()
        assertEquals(ComputeBackend.CPU_ONLY, running.await().backend)
        assertEquals(ComputeBackend.GPU_METAL, reload.await())
        awaitCondition { engine.runsLoadedCpuModel }
        assertTrue(fallback.isFallbackActive)
        fallback.onEnterForeground()
        awaitCondition { engine.usesGpu }
        assertEquals(metal, engine.backendConfig)

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun aReloadQueuedOnAGpuEngineBeforeTheBackgroundIsNotUndoneByTheForeground() = runTest {
        val hold = NativeHold()
        val fake = FakeWhisperBridge()
        val bridge = object : NativeWhisperBridge by fake {
            override fun transcribe(handle: Long, samples: FloatArray, count: Int, params: RawTranscribeParams): Int {
                hold.hold()
                return fake.transcribe(handle, samples, count, params)
            }
        }
        val engine = openTestEngine(bridge, metal, available)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        val running = async(Dispatchers.Default) { runCatching { engine.transcribe(FloatArray(16_000)) } }
        awaitCondition { hold.isHeld }
        val wanted = BackendConfig(backend = ComputeBackend.CPU_ONLY, cpuThreads = 3)
        val reload = async(Dispatchers.Default, CoroutineStart.UNDISPATCHED) { engine.reinitialize(wanted) } // now queued

        fallback.onEnterBackground()
        withContext(Dispatchers.Default) { delay(50) } // the transition is applied while the reload is still queued
        hold.release()
        assertIs<InferenceCancelledException>(running.await().exceptionOrNull())
        assertEquals(ComputeBackend.CPU_ONLY, reload.await())
        withContext(Dispatchers.Default) { delay(50) }
        fallback.onEnterForeground()
        withContext(Dispatchers.Default) { delay(50) }
        assertEquals(wanted, engine.backendConfig)
        assertFalse(fallback.isFallbackActive)

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun transitionsDuringAReloadKeepTheReloadedConfiguration() = runTest {
        val hold = NativeHold()
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, BackendConfig.CPU, available)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        bridge.initStatus = { kind ->
            if (kind == WhisperBackendKind.METAL) hold.hold()
            WhisperStatus.OK
        }
        val reload = async(Dispatchers.Default) { engine.reinitialize(metal) }
        awaitCondition { hold.isHeld } // no model is loaded: the old one is freed, the new one not there yet
        fallback.onEnterForeground()
        withContext(Dispatchers.Default) { delay(50) }
        fallback.onEnterBackground()
        withContext(Dispatchers.Default) { delay(50) }
        hold.release()
        assertEquals(ComputeBackend.GPU_METAL, reload.await())
        awaitCondition { fallback.isFallbackActive }
        assertEquals(WhisperBackgroundFallback.cpuFallbackOf(metal), engine.backendConfig)
        fallback.onEnterForeground()
        awaitCondition { engine.usesGpu }
        assertEquals(metal, engine.backendConfig)

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun reloadFailuresAreReportedAndTheEngineKeepsWorking() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        val errors = ConcurrentLog<Throwable>()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope, onError = { errors.add(it) })
        bridge.initStatus = { if (it == WhisperBackendKind.CPU) WhisperStatus.OUT_OF_MEMORY else WhisperStatus.OK }

        fallback.onEnterBackground()
        awaitCondition { errors.items.size == 1 }
        assertIs<com.donfuldauer.kggml.core.OutOfMemoryException>(errors.items.single())
        assertEquals(metal, engine.backendConfig) // restored
        assertFalse(fallback.isFallbackActive)
        assertTrue(engine.transcribe(FloatArray(16_000)).segments.isNotEmpty())

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun closedEngineIsIgnored() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        engine.close()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        fallback.onEnterBackground()
        withContext(Dispatchers.Default) { delay(50) }
        assertEquals(1, bridge.inits.items.size)
        fallback.close()
        scope.cancel()
    }

    @Test
    fun aFailedForegroundRestoreKeepsTheFallbackAndTheNextForegroundRetries() = runTest {
        // #387 B048: the saved GPU configuration was dropped before the restore, so a failed restore lost it.
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val errors = ConcurrentLog<Throwable>()
        val fallback = WhisperBackgroundFallback(engine, scope, onError = { errors.add(it) })
        fallback.onEnterBackground()
        awaitCondition { fallback.isFallbackActive }

        bridge.initStatus = { kind -> if (kind == WhisperBackendKind.METAL) WhisperStatus.OUT_OF_MEMORY else WhisperStatus.OK }
        fallback.onEnterForeground()
        awaitCondition { errors.items.size == 1 }
        assertTrue(fallback.isFallbackActive)
        assertFalse(engine.usesGpu)

        bridge.initStatus = { WhisperStatus.OK }
        fallback.onEnterForeground()
        awaitCondition { engine.usesGpu }
        assertEquals(metal, engine.backendConfig)
        awaitCondition { !fallback.isFallbackActive }

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun closingTheControllerDuringTheCpuReloadStillRecordsTheFallback() = runTest {
        // #387 B049: a cancelled reload that completed on the engine thread left the CPU engine unrecorded.
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        val hold = NativeHold()
        bridge.initStatus = { kind ->
            if (kind == WhisperBackendKind.CPU) {
                hold.hold() // the CPU reload is running on the engine thread
            }
            WhisperStatus.OK
        }
        fallback.onEnterBackground()
        awaitCondition { hold.isHeld }
        fallback.close()
        hold.release()
        awaitCondition { engine.runsLoadedCpuModel }
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        assertTrue(fallback.isFallbackActive, "the engine runs on the CPU fallback this controller installed")

        scope.cancel()
        engine.close()
    }

    @Test
    fun theFallbackIsNotActiveWhileTheGpuModelStillRuns() = runTest {
        // #387: the foreground configuration is recorded before the reload, but the fallback is only active once
        // the engine runs on the CPU.
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        val hold = NativeHold()
        bridge.initStatus = { kind ->
            if (kind == WhisperBackendKind.CPU) hold.hold()
            WhisperStatus.OK
        }
        fallback.onEnterBackground()
        awaitCondition { hold.isHeld } // the reload is running: the configuration is recorded, no CPU model yet
        assertFalse(fallback.isFallbackActive)
        hold.release()
        awaitCondition { fallback.isFallbackActive }
        assertFalse(engine.usesGpu)

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun aBackgroundReloadWithNoModelLoadedIsRetried() = runTest {
        // #387: after a reload and its rollback both failed, the engine reports the CPU but holds no model; the next
        // background transition must reload instead of taking that for an installed fallback.
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        bridge.initStatus = { WhisperStatus.OUT_OF_MEMORY }
        assertFailsWith<OutOfMemoryException> { engine.reinitialize(BackendConfig.CPU) }
        assertFalse(engine.isModelLoaded)

        bridge.initStatus = { WhisperStatus.OK }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        fallback.onEnterBackground()
        awaitCondition { engine.runsLoadedCpuModel }
        assertTrue(fallback.isFallbackActive)
        fallback.onEnterForeground()
        awaitCondition { engine.usesGpu }

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun aBackgroundTransitionRetriesTheCpuReloadWhenAFailedRestoreLeftNoModel() = runTest {
        // #387: the foreground restore and its CPU rollback both fail, so no model is loaded while the foreground
        // configuration stays saved; the next background transition must reload the CPU fallback, not skip it.
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        val errors = ConcurrentLog<Throwable>()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope, onError = { errors.add(it) })
        fallback.onEnterBackground()
        awaitCondition { engine.runsLoadedCpuModel }

        bridge.initStatus = { WhisperStatus.OUT_OF_MEMORY }
        fallback.onEnterForeground()
        awaitCondition { errors.items.size == 1 }
        assertFalse(engine.isModelLoaded)
        assertFalse(fallback.isFallbackActive)

        bridge.initStatus = { WhisperStatus.OK }
        fallback.onEnterBackground()
        awaitCondition { engine.runsLoadedCpuModel }
        assertEquals(WhisperBackgroundFallback.cpuFallbackOf(metal), engine.backendConfig)
        assertTrue(fallback.isFallbackActive)
        fallback.onEnterForeground()
        awaitCondition { engine.usesGpu }
        assertEquals(metal, engine.backendConfig)

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun aReinitializeWhoseRestoreAlsoFailsReportsNoGpu() = runTest {
        // #387 B050: with no model loaded the engine kept reporting the old GPU backend.
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        assertTrue(engine.usesGpu)
        bridge.initStatus = { WhisperStatus.OUT_OF_MEMORY }
        assertFailsWith<OutOfMemoryException> { engine.reinitialize(BackendConfig.CPU) }
        assertFalse(engine.usesGpu)
        assertEquals(ComputeBackend.CPU_ONLY, engine.activeBackend)
        engine.close()
    }

    @Test
    fun awaitReadyWaitsForTheCpuReloadThatWasReported() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        fallback.awaitReady() // nothing reported
        assertTrue(engine.usesGpu)

        val hold = NativeHold()
        bridge.initStatus = { kind ->
            if (kind == WhisperBackendKind.CPU) hold.hold()
            WhisperStatus.OK
        }
        fallback.onEnterBackground()
        val ready = async(Dispatchers.Default) { fallback.awaitReady() }
        awaitCondition { hold.isHeld }
        assertFalse(engine.usesGpu, "the GPU model is freed first, so usesGpu does not tell that the reload finished")
        withContext(Dispatchers.Default) { delay(50) }
        assertFalse(ready.isCompleted)
        hold.release()
        ready.await()
        assertTrue(engine.runsLoadedCpuModel)
        fallback.onEnterForeground()
        fallback.awaitReady()
        assertTrue(engine.usesGpu)

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun awaitReadyThrowsWhileAFailedCpuReloadLeavesTheEngineOnTheGpu() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        val errors = ConcurrentLog<Throwable>()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope, onError = { errors.add(it) })
        bridge.initStatus = { if (it == WhisperBackendKind.CPU) WhisperStatus.OUT_OF_MEMORY else WhisperStatus.OK }
        fallback.onEnterBackground()
        repeat(2) { assertFailsWith<OutOfMemoryException> { fallback.awaitReady() } }
        assertEquals(1, errors.items.size)
        assertTrue(engine.usesGpu)

        fallback.onEnterForeground()
        fallback.awaitReady() // the GPU may be used again

        // The next background transition tries again.
        bridge.initStatus = { WhisperStatus.OK }
        fallback.onEnterBackground()
        fallback.awaitReady()
        assertTrue(engine.runsLoadedCpuModel)

        // A failed restore keeps the CPU model, which may transcribe.
        bridge.initStatus = { if (it == WhisperBackendKind.CPU) WhisperStatus.OK else WhisperStatus.OUT_OF_MEMORY }
        fallback.onEnterForeground()
        fallback.awaitReady()
        assertEquals(2, errors.items.size)
        assertTrue(engine.runsLoadedCpuModel)

        fallback.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun awaitReadyReturnsOnceTheControllerStopped() = runTest {
        val bridge = FakeWhisperBridge()
        val engine = openTestEngine(bridge, metal, available)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val hold = NativeHold()
        bridge.initStatus = { kind ->
            if (kind == WhisperBackendKind.CPU) hold.hold()
            WhisperStatus.OK
        }
        val closed = WhisperBackgroundFallback(engine, scope)
        closed.onEnterBackground()
        val waiting = async(Dispatchers.Default) { closed.awaitReady() }
        awaitCondition { hold.isHeld }
        closed.close()
        hold.release() // the running reload is not abandoned
        waiting.await()
        closed.onEnterBackground()
        closed.awaitReady()

        scope.cancel()
        val neverStarted = WhisperBackgroundFallback(engine, scope)
        neverStarted.onEnterBackground()
        neverStarted.awaitReady()
        engine.close()
    }
}
