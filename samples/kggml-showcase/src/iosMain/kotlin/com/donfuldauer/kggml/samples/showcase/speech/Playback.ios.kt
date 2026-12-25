package com.donfuldauer.kggml.samples.showcase.speech

import kotlin.time.Duration.Companion.seconds
import kotlin.time.DurationUnit
import kotlin.time.toDuration
import kotlinx.cinterop.BetaInteropApi
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.ObjCObjectVar
import kotlinx.cinterop.alloc
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.set
import kotlinx.cinterop.value
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.withTimeoutOrNull
import platform.AVFAudio.AVAudioEngine
import platform.AVFAudio.AVAudioFormat
import platform.AVFAudio.AVAudioPCMBuffer
import platform.AVFAudio.AVAudioPlayerNode
import platform.AVFAudio.AVAudioPlayerNodeCompletionDataPlayedBack
import platform.AVFAudio.AVAudioSession
import platform.AVFAudio.AVAudioSessionCategoryPlayback
import platform.AVFAudio.setActive
import platform.Foundation.NSError

/** An `AVAudioPlayerNode` fed one buffer per chunk, in the `Playback` category (heard with the ring switch off too). */
@OptIn(ExperimentalForeignApi::class)
actual fun platformAudioPlayback(): AudioPlayback = AudioPlayback { audio, sampleRate ->
    activateSession()
    val engine = AVAudioEngine()
    val player = AVAudioPlayerNode()
    val format = AVAudioFormat(standardFormatWithSampleRate = sampleRate.toDouble(), channels = 1u)
    engine.attachNode(player)
    engine.connect(player, engine.mainMixerNode, format)
    try {
        start(engine)
        player.play()
        var frames = 0L
        var lastPlayed: CompletableDeferred<Unit>? = null
        audio.collect { chunk ->
            if (chunk.isNotEmpty()) {
                val played = CompletableDeferred<Unit>()
                player.scheduleBuffer(bufferOf(chunk, format), AVAudioPlayerNodeCompletionDataPlayedBack) { _ ->
                    val _ = played.complete(Unit) // false: already completed, nothing to do.
                }
                frames += chunk.size
                lastPlayed = played
            }
        }
        // Never longer than all of the audio plus a margin: a route change can stop the engine and swallow the callback.
        val audioLength = (frames.toDouble() / sampleRate).toDuration(DurationUnit.SECONDS)
        lastPlayed?.let { played ->
            val heard = withTimeoutOrNull(audioLength + Session.MARGIN_SECONDS.seconds) { played.await() }
            // The callback also comes when the player is stopped, e.g. by a route change that stops the engine.
            check(heard != null && engine.running) { "The audio output stopped before the end of the speech" }
        }
    } finally {
        player.stop()
        engine.stop()
        // Best effort: gives the audio back to other apps.
        val _ = AVAudioSession.sharedInstance().setActive(false, withOptions = Session.NOTIFY_OTHERS_ON_DEACTIVATION, error = null)
    }
}

@OptIn(ExperimentalForeignApi::class, BetaInteropApi::class)
private fun activateSession() = memScoped {
    val session = AVAudioSession.sharedInstance()
    val error = alloc<ObjCObjectVar<NSError?>>()
    check(session.setCategory(AVAudioSessionCategoryPlayback, error.ptr) && session.setActive(true, error.ptr)) {
        "The audio session cannot play: ${error.value?.localizedDescription}"
    }
}

@OptIn(ExperimentalForeignApi::class, BetaInteropApi::class)
private fun start(engine: AVAudioEngine) = memScoped {
    val error = alloc<ObjCObjectVar<NSError?>>()
    check(engine.startAndReturnError(error.ptr)) { "AVAudioEngine did not start: ${error.value?.localizedDescription}" }
}

@OptIn(ExperimentalForeignApi::class)
private fun bufferOf(chunk: FloatArray, format: AVAudioFormat): AVAudioPCMBuffer {
    val buffer = AVAudioPCMBuffer(pCMFormat = format, frameCapacity = chunk.size.toUInt())
    buffer.frameLength = chunk.size.toUInt()
    val channel = checkNotNull(buffer.floatChannelData?.get(0)) { "no float channel" }
    for (i in chunk.indices) channel[i] = chunk[i]
    return buffer
}

private object Session {
    /** `AVAudioSessionSetActiveOptionNotifyOthersOnDeactivation`. */
    const val NOTIFY_OTHERS_ON_DEACTIVATION = 0x1uL
    const val MARGIN_SECONDS = 2
}
