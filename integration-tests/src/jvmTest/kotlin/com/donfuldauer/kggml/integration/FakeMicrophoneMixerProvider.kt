package com.donfuldauer.kggml.integration

import java.lang.reflect.InvocationHandler
import java.lang.reflect.Method
import java.lang.reflect.Proxy
import java.util.concurrent.atomic.AtomicInteger
import javax.sound.sampled.AudioFormat
import javax.sound.sampled.AudioSystem
import javax.sound.sampled.DataLine
import javax.sound.sampled.Line
import javax.sound.sampled.Mixer
import javax.sound.sampled.TargetDataLine
import javax.sound.sampled.spi.MixerProvider
import kotlin.math.PI
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * A `javax.sound.sampled` mixer with one fake microphone (16 kHz mono 16-bit PCM: a 440 Hz tone), registered through
 * `META-INF/services` so `kggml-audio`'s real JVM path (`AudioSystem` → `TargetDataLine`) runs without a sound card.
 * [failAfterReads] makes the line report end of stream (`read` returns `-1`), as a disconnected device does.
 */
class FakeMicrophoneMixerProvider : MixerProvider() {
    override fun getMixerInfo(): Array<Mixer.Info> = arrayOf(INFO)

    override fun getMixer(info: Mixer.Info?): Mixer {
        require(info == INFO) { "unknown mixer $info" }
        return proxy(Mixer::class.java, "FakeMixer") { method, args ->
            when (method.name) {
                "getMixerInfo" -> INFO
                "isLineSupported" -> supports(args!![0] as Line.Info)
                "getLine" -> openLine()
                "getMaxLines" -> AudioSystem.NOT_SPECIFIED
                "getTargetLineInfo" -> arrayOf<Line.Info>(LINE_INFO)
                "getLineInfo" -> Line.Info(Mixer::class.java)
                else -> defaultFor(method.returnType)
            }
        }
    }

    companion object {
        const val NAME = "Kggml fake microphone"
        val FORMAT = AudioFormat(16_000f, 16, 1, true, false)
        private val INFO = object : Mixer.Info(NAME, "Kggml", "integration test microphone", "1") {}
        private val LINE_INFO = DataLine.Info(TargetDataLine::class.java, FORMAT)

        /** Reads served before the line reports end of stream; `null`: never. */
        @Volatile
        var failAfterReads: Int? = null

        /** Lines opened and closed since [reset]. */
        val opened = AtomicInteger()
        val closed = AtomicInteger()

        fun reset(failAfterReads: Int? = null) {
            this.failAfterReads = failAfterReads
            opened.set(0)
            closed.set(0)
        }

        /** Makes `AudioSystem` pick this mixer for microphone lines, whatever the host's sound devices. */
        fun selectAsDefault() {
            System.setProperty("javax.sound.sampled.TargetDataLine", "${FakeMicrophoneMixerProvider::class.java.name}#$NAME")
        }

        private fun supports(info: Line.Info): Boolean =
            info is DataLine.Info && info.lineClass == TargetDataLine::class.java && info.formats.any { it.matches(FORMAT) }

        private fun openLine(): TargetDataLine {
            var open = false
            var sample = 0L
            var reads = 0
            return proxy(TargetDataLine::class.java, "FakeTargetDataLine") { method, args ->
                when (method.name) {
                    "open" -> {
                        open = true
                        opened.incrementAndGet()
                        null
                    }
                    "close" -> {
                        if (open) closed.incrementAndGet()
                        open = false
                        null
                    }
                    "isOpen", "isActive", "isRunning" -> open
                    "getFormat" -> FORMAT
                    "getLineInfo" -> LINE_INFO
                    "read" -> {
                        val bytes = args!![0] as ByteArray
                        val offset = args[1] as Int
                        val length = args[2] as Int
                        if (failAfterReads?.let { reads++ >= it } == true) return@proxy -1
                        for (i in 0 until length / 2) {
                            val value = (sin(2 * PI * 440 * sample++ / 16_000) * 8_000).roundToInt()
                            bytes[offset + 2 * i] = (value and 0xFF).toByte()
                            bytes[offset + 2 * i + 1] = (value shr 8).toByte()
                        }
                        length - length % 2
                    }
                    else -> defaultFor(method.returnType)
                }
            }
        }

        private fun <T> proxy(type: Class<T>, name: String, handle: (Method, Array<Any?>?) -> Any?): T {
            val handler = InvocationHandler { self, method, args ->
                when (method.name) {
                    "equals" -> self === args?.get(0)
                    "hashCode" -> System.identityHashCode(self)
                    "toString" -> name
                    else -> handle(method, args)
                }
            }
            return type.cast(Proxy.newProxyInstance(type.classLoader, arrayOf(type), handler))
        }

        private fun defaultFor(type: Class<*>): Any? = when {
            type == java.lang.Boolean.TYPE -> false
            type == Integer.TYPE -> 0
            type == java.lang.Long.TYPE -> 0L
            type == java.lang.Float.TYPE -> 0f
            type.isArray -> java.lang.reflect.Array.newInstance(type.componentType, 0)
            else -> null
        }
    }
}
