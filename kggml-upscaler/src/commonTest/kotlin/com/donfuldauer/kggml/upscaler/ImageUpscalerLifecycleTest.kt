package com.donfuldauer.kggml.upscaler

import com.donfuldauer.kggml.core.SerialDispatcherFactory
import com.donfuldauer.kggml.testing.EngineLifecycleContract
import com.donfuldauer.kggml.testing.NativeWorkGate
import kotlin.test.assertEquals
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.toList

/** The shared engine lifecycle suite ([EngineLifecycleContract]) on [ImageUpscaler] and [FakeUpscalerBridge]. */
internal class ImageUpscalerLifecycleTest : EngineLifecycleContract<ImageUpscaler, FakeUpscalerBridge>() {
    private val image = FakeUpscalerBridge.rgb(8, 6)

    override fun newBridge(): FakeUpscalerBridge = FakeUpscalerBridge(tiles = 200)

    override suspend fun open(bridge: FakeUpscalerBridge, dispatcherFactory: SerialDispatcherFactory): ImageUpscaler =
        openTestUpscaler(bridge, dispatcherFactory = dispatcherFactory)

    /** Upscalers plus native images that were allocated but not freed. */
    override fun liveHandles(bridge: FakeUpscalerBridge): Int =
        bridge.live.size + bridge.imagesAllocated.load() - bridge.imagesFreed.load()

    override fun gate(bridge: FakeUpscalerBridge): NativeWorkGate = bridge.gate

    override suspend fun infer(engine: ImageUpscaler) {
        assertEquals(image.width * engine.scale, engine.upscaleImage(image).width)
    }

    override suspend fun inferFailure(engine: ImageUpscaler): Throwable? = runCatching {
        (engine.upscale(image).toList().last() as? UpscaleEvent.Error)?.exception
    }.fold({ it }, { it })

    override fun abortActive(engine: ImageUpscaler): Boolean = engine.abortActiveUpscale()

    override fun callsAfterClose(engine: ImageUpscaler): List<suspend () -> Unit> = listOf(
        { engine.upscale(image) },
        { engine.upscaleImage(image) },
    )

    override fun stream(engine: ImageUpscaler): Flow<Any?> = engine.upscale(image)

    /** Close while the final send() of the image may be suspended on the upscaler thread. */
    override fun closesAt(event: Any?): Boolean = event is UpscaleEvent.Completed
}
