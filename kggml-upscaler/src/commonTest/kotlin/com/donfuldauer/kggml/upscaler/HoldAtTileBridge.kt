package com.donfuldauer.kggml.upscaler

import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource

/**
 * Wraps a (real) [NativeUpscalerBridge] so that an upscale holds at progress point [tile]: after forwarding it to the
 * engine's listener, the native progress callback waits (on the upscaling thread, inside native code) until the
 * upscaler's abort flag is latched, at most 30 s. A test that aborts when it sees that tile therefore always lands the
 * abort before the next tile boundary, however fast the native tile loop is.
 */
internal class HoldAtTileBridge(private val real: NativeUpscalerBridge, private val tile: Int) : NativeUpscalerBridge by real {
    override fun upscale(upscaler: Long, input: RawImageInput, listener: UpscaleProgressListener?): RawImageResult =
        real.upscale(upscaler, input) { t, total, seconds ->
            listener?.onProgress(t, total, seconds)
            if (t == tile) {
                val deadline = TimeSource.Monotonic.markNow() + 30.seconds
                while (!real.abortRequested(upscaler) && deadline.hasNotPassedNow()) {
                    // spin: the collector latches the abort as soon as it sees this tile
                }
            }
        }
}
