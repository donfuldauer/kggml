package com.donfuldauer.kggml.whisper

import com.donfuldauer.kggml.core.BackendConfig
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.testing.awaitCondition
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.test.runTest
import platform.Foundation.NSNotificationCenter
import platform.UIKit.UIApplicationDidBecomeActiveNotification
import platform.UIKit.UIApplicationDidEnterBackgroundNotification
import platform.UIKit.UIApplicationWillEnterForegroundNotification

/**
 * `observeAppLifecycle` on the real notification center (#551). The test binary has no `UIApplication`, so the initial
 * state reads as "not in the background"; `AppLifecycleTest` covers an app that starts in the background.
 */
class IosAppLifecycleTest {
    @Test
    fun notificationsMoveTheEngineToTheCpuAndBack() = runTest {
        val bridge = FakeWhisperBridge()
        val metal = BackendConfig(backend = ComputeBackend.GPU_METAL)
        val engine = openTestEngine(bridge, metal, setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL))
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val handle = engine.observeAppLifecycle(scope)
        assertEquals(ComputeBackend.GPU_METAL, engine.transcribe(FloatArray(16_000)).backend)
        assertEquals(1, bridge.inits.items.size, "no reload when the app is not in the background")

        for (foreground in listOf(UIApplicationWillEnterForegroundNotification, UIApplicationDidBecomeActiveNotification)) {
            post(UIApplicationDidEnterBackgroundNotification)
            awaitCondition { engine.runsLoadedCpuModel }
            post(foreground)
            awaitCondition { engine.usesGpu }
            assertEquals(metal, engine.backendConfig)
        }

        handle.close()
        scope.cancel()
        engine.close()
    }

    @Test
    fun aControllerFollowsTheNotifications() = runTest {
        val metal = BackendConfig(backend = ComputeBackend.GPU_METAL)
        val engine = openTestEngine(FakeWhisperBridge(), metal, setOf(ComputeBackend.CPU_ONLY, ComputeBackend.GPU_METAL))
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val fallback = WhisperBackgroundFallback(engine, scope)
        val observer = fallback.observeAppLifecycle()
        post(UIApplicationDidEnterBackgroundNotification)
        fallback.awaitReady()
        assertEquals(ComputeBackend.CPU_ONLY, engine.transcribe(FloatArray(16_000)).backend)
        post(UIApplicationWillEnterForegroundNotification)
        fallback.awaitReady()
        assertEquals(ComputeBackend.GPU_METAL, engine.transcribe(FloatArray(16_000)).backend)

        observer.close()
        fallback.close()
        scope.cancel()
        engine.close()
    }

    private fun post(name: String?) = NSNotificationCenter.defaultCenter.postNotificationName(name!!, null)
}
