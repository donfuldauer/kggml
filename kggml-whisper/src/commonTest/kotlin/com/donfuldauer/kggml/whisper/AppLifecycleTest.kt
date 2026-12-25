package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestCoroutineScheduler
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withContext

/** #551: an engine that starts being observed while the app is already in the background. */
class AppLifecycleTest {
    private val available = setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL)
    private val metal = BackendConfig(backend = ComputeBackend.GPU_METAL, cpuThreads = 2)

    /** An app whose state the test sets; [posted] holds the blocks waiting for the main thread. */
    private class FakeLifecycle(var background: Boolean, override val isMainThread: Boolean = true) : AppLifecycle {
        val posted = mutableListOf<() -> Unit>()
        var observers = 0
        private var onBackground: () -> Unit = {}
        private var onForeground: () -> Unit = {}
        private var runningPosted = false

        override fun isInBackground(): Boolean {
            check(isMainThread || runningPosted) { "applicationState read off the main thread" }
            return background
        }

        override fun postToMain(block: () -> Unit) {
            posted += block
        }

        override fun observe(onBackground: () -> Unit, onForeground: () -> Unit): AutoCloseable {
            this.onBackground = onBackground
            this.onForeground = onForeground
            observers++
            return AutoCloseable { observers-- }
        }

        fun runPosted() {
            runningPosted = true
            posted.forEach { it() }
            posted.clear()
            runningPosted = false
        }

        fun enter(background: Boolean) {
            this.background = background
            if (background) onBackground() else onForeground()
        }
    }

    private class Fixture(val bridge: FakeWhisperBridge, val engine: WhisperEngine, val scope: CoroutineScope) {
        val errors = mutableListOf<Throwable>()

        fun observe(lifecycle: AppLifecycle) = engine.observeLifecycle(lifecycle, scope, true) { errors += it }

        suspend fun transcribe() = engine.transcribe(FloatArray(16_000)).backend
    }

    private fun lifecycleTest(
        scope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.Default),
        config: BackendConfig = metal,
        body: suspend Fixture.(TestScope) -> Unit,
    ) = runTest {
        val bridge = FakeWhisperBridge()
        val fixture = Fixture(bridge, openTestEngine(bridge, config, available), scope)
        fixture.body(this)
        assertTrue(fixture.errors.isEmpty(), "unexpected ${fixture.errors}")
        fixture.scope.cancel()
        fixture.engine.close()
    }

    @Test
    fun anAppAlreadyInTheBackgroundTranscribesOnTheCpuFromTheFirstCall() = lifecycleTest {
        val lifecycle = FakeLifecycle(background = true)
        val handle = observe(lifecycle)
        // No waiting: the reload is ahead of this call in the engine's queue.
        assertEquals(ComputeBackend.CPU_ONLY, transcribe())
        assertEquals(WhisperBackgroundFallback.cpuFallbackOf(metal), engine.backendConfig)

        lifecycle.enter(background = false)
        awaitCondition { engine.usesGpu }
        assertEquals(metal, engine.backendConfig)
        handle.close()
        assertEquals(0, lifecycle.observers)
    }

    @Test
    fun theInitialSwitchIsQueuedBeforeTheScopeRuns() {
        val scheduler = TestCoroutineScheduler() // runs only when the test advances it, like a busy main thread
        lifecycleTest(CoroutineScope(SupervisorJob() + StandardTestDispatcher(scheduler))) { test ->
            observe(FakeLifecycle(background = true)).use {
                awaitCondition { engine.runsLoadedCpuModel } // without a turn of the scope
                val running = test.async(Dispatchers.Default) { transcribe() }
                awaitCondition {
                    scheduler.advanceUntilIdle()
                    running.isCompleted
                }
                assertEquals(ComputeBackend.CPU_ONLY, running.await())
            }
        }
    }

    @Test
    fun anActiveAppIsNotReloaded() = lifecycleTest {
        val lifecycle = FakeLifecycle(background = false)
        observe(lifecycle).use {
            assertEquals(ComputeBackend.GPU_METAL, transcribe())
            lifecycle.enter(background = false) // the app becomes active
            withContext(Dispatchers.Default) { delay(50) }
            assertEquals(1, bridge.inits.items.size)
        }
    }

    @Test
    fun aCpuEngineIsNotReloadedInTheBackground() = lifecycleTest(config = BackendConfig.CPU) {
        observe(FakeLifecycle(background = true)).use {
            assertEquals(ComputeBackend.CPU_ONLY, transcribe())
            assertEquals(1, bridge.inits.items.size)
        }
    }

    @Test
    fun aForegroundRightAfterTheInitialSwitchIsNotLost() = lifecycleTest {
        val lifecycle = FakeLifecycle(background = true)
        observe(lifecycle).use {
            lifecycle.enter(background = false) // while the CPU reload is still queued or running
            awaitCondition { bridge.inits.items.size == 3 }
            awaitCondition { engine.usesGpu }
            assertEquals(metal, engine.backendConfig)
        }
    }

    @Test
    fun offTheMainThreadTheStateIsCheckedByAPostedBlock() = lifecycleTest {
        val lifecycle = FakeLifecycle(background = true, isMainThread = false)
        observe(lifecycle).use {
            assertEquals(1, lifecycle.posted.size)
            assertTrue(engine.usesGpu)
            lifecycle.runPosted()
            awaitCondition { engine.runsLoadedCpuModel }
        }
    }

    @Test
    fun offTheMainThreadAnActiveAppOrAClosedHandleIsLeftAlone() = lifecycleTest {
        val active = FakeLifecycle(background = false, isMainThread = false)
        observe(active).use { active.runPosted() }
        val closed = FakeLifecycle(background = true, isMainThread = false)
        observe(closed).close()
        closed.runPosted()
        withContext(Dispatchers.Default) { delay(50) }
        assertEquals(1, bridge.inits.items.size)
        assertTrue(engine.usesGpu)
    }

    @Test
    fun aControllerReportsTheLifecycleItObserves() = lifecycleTest {
        val lifecycle = FakeLifecycle(background = true)
        val fallback = WhisperBackgroundFallback(engine, scope) { errors += it }
        val observer = fallback.observeLifecycle(lifecycle)
        fallback.awaitReady()
        assertEquals(ComputeBackend.CPU_ONLY, transcribe())
        lifecycle.enter(background = false)
        fallback.awaitReady()
        assertEquals(ComputeBackend.GPU_METAL, transcribe())
        observer.close()
        assertEquals(0, lifecycle.observers)
        fallback.close()
    }

    @Test
    fun aControllerObservedOffTheMainThreadIsCheckedByAPostedBlock() = lifecycleTest {
        val fallback = WhisperBackgroundFallback(engine, scope) { errors += it }
        val closed = FakeLifecycle(background = true, isMainThread = false)
        fallback.observeLifecycle(closed).close()
        closed.runPosted()
        fallback.awaitReady()
        assertTrue(engine.usesGpu)

        val lifecycle = FakeLifecycle(background = true, isMainThread = false)
        fallback.observeLifecycle(lifecycle).use {
            lifecycle.runPosted()
            fallback.awaitReady()
            assertTrue(engine.runsLoadedCpuModel)
        }
        fallback.close()
    }
}
