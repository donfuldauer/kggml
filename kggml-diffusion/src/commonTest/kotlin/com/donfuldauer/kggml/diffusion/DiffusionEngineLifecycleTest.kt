package com.donfuldauer.kggml.diffusion

import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.testing.EngineLifecycleContract
import com.donfuldauer.kggml.testing.NativeWorkGate
import kotlin.test.assertEquals
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.toList

/** The shared engine lifecycle suite ([EngineLifecycleContract]) on [DiffusionEngine] and [FakeDiffusionBridge]. */
internal class DiffusionEngineLifecycleTest : EngineLifecycleContract<DiffusionEngine, FakeDiffusionBridge>() {
    private val params = DiffusionGenerationParams(prompt = "a lighthouse at dusk", width = 64, height = 32, sampleSteps = 4)

    override fun newBridge(): FakeDiffusionBridge = FakeDiffusionBridge()

    override suspend fun open(bridge: FakeDiffusionBridge, dispatcherFactory: SerialDispatcherFactory): DiffusionEngine =
        openTestEngine(bridge, dispatcherFactory = dispatcherFactory)

    /** Contexts plus native images that were allocated but not freed. */
    override fun liveHandles(bridge: FakeDiffusionBridge): Int =
        bridge.live.size + bridge.imagesAllocated.load() - bridge.imagesFreed.load()

    override fun gate(bridge: FakeDiffusionBridge): NativeWorkGate = bridge.gate

    override suspend fun infer(engine: DiffusionEngine) {
        assertEquals(params.width, engine.generateImage(params).width)
    }

    override suspend fun inferFailure(engine: DiffusionEngine): Throwable? = runCatching {
        (engine.generate(params).toList().last() as? DiffusionEvent.Error)?.exception
    }.fold({ it }, { it })

    override fun abortActive(engine: DiffusionEngine): Boolean = engine.abortActiveGeneration()

    override fun callsAfterClose(engine: DiffusionEngine): List<suspend () -> Unit> = listOf(
        { engine.generate(params) },
        { engine.generateImage(params) },
    )

    override fun stream(engine: DiffusionEngine): Flow<Any?> = engine.generate(params.copy(sampleSteps = 200))

    /** Close while the final send() of the image may be suspended on the engine thread. */
    override fun closesAt(event: Any?): Boolean = event is DiffusionEvent.Completed
}
