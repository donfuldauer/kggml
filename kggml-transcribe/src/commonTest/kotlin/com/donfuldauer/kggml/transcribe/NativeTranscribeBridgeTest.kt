package com.donfuldauer.kggml.transcribe

import com.donfuldauer.kggml.core.BackendUnavailableException
import com.donfuldauer.kggml.core.ComputeBackend
import com.donfuldauer.kggml.core.InvalidInputException
import com.donfuldauer.kggml.core.ModelLoadException
import com.donfuldauer.kggml.core.NativeFailureException
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.incrementAndFetch
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

/** The bridge helpers shared by every platform: backend kinds, the lazy bridge holder and the native error mapping. */
class NativeTranscribeBridgeTest {
    @Test
    fun everyConcreteBackendHasANativeKind() {
        assertEquals(TranscribeBackendKind.CPU, TranscribeBackendKind.of(ComputeBackend.CPU_ONLY))
        assertEquals(TranscribeBackendKind.METAL, TranscribeBackendKind.of(ComputeBackend.GPU_METAL))
        assertEquals(TranscribeBackendKind.VULKAN, TranscribeBackendKind.of(ComputeBackend.GPU_VULKAN))
        assertEquals(TranscribeBackendKind.COREML, TranscribeBackendKind.of(ComputeBackend.NPU_COREML))
        assertEquals(TranscribeBackendKind.OPENCL, TranscribeBackendKind.of(ComputeBackend.GPU_OPENCL))
        assertFailsWith<IllegalStateException> { TranscribeBackendKind.of(ComputeBackend.AUTO) }
    }

    @Test
    fun nativeBackendNamesMapToComputeBackends() {
        assertEquals(ComputeBackend.CPU_ONLY, TranscribeBackendKind.fromName("CPU"))
        assertEquals(ComputeBackend.GPU_METAL, TranscribeBackendKind.fromName("metal"))
        assertEquals(ComputeBackend.GPU_VULKAN, TranscribeBackendKind.fromName("Vulkan"))
        assertNull(TranscribeBackendKind.fromName("cuda"))
        assertNull(TranscribeBackendKind.fromName(""))
    }

    @Test
    fun theHolderCreatesTheBridgeOnce() {
        val created = AtomicInt(0)
        val bridge = FakeTranscribeBridge()
        val holder = TranscribeBridgeHolder {
            val _ = created.incrementAndFetch() // Counted only; the bridge is the shared fake.
            bridge
        }
        assertSame(bridge, holder.get())
        assertSame(bridge, holder.get())
        assertEquals(1, created.load())
    }

    @Test
    fun aLibraryLoadFailureIsANativeFailure() {
        val cause = IllegalStateException("libkggml_transcribe_jni not found")
        val holder = TranscribeBridgeHolder { throw cause }
        val e = assertFailsWith<NativeFailureException> { holder.get() }
        assertSame(cause, e.cause)
        assertTrue(e.message.orEmpty().contains("libkggml_transcribe_jni not found"), e.message)
        // A failure without a message names its type.
        val unnamed = assertFailsWith<NativeFailureException> { TranscribeBridgeHolder { throw IllegalStateException() }.get() }
        assertTrue(unnamed.message.orEmpty().contains("IllegalStateException"), unnamed.message)
    }

    @Test
    fun aTypedFailureOfTheFactoryPassesThrough() {
        val typed = ModelLoadException("bad")
        assertSame(typed, assertFailsWith<ModelLoadException> { TranscribeBridgeHolder { throw typed }.get() })
    }

    @Test
    fun nativeErrorsNameTheStatusAndTheDiagnostic() {
        val bridge = FakeTranscribeBridge()
        val invalid = bridge.nativeError(TranscribeStatus.INVALID_ARGUMENT, "run", detail = "count < 0")
        assertTrue(invalid is InvalidInputException)
        assertEquals("run failed: KGGML_STATUS_2 (2): count < 0", invalid.message)
        val bare = bridge.nativeError(TranscribeStatus.NATIVE_FAILURE, "free", detail = "")
        assertEquals("free failed: KGGML_STATUS_6 (6)", bare.message)
        val backend = bridge.nativeError(TranscribeStatus.BACKEND_UNAVAILABLE, "init", ComputeBackend.GPU_VULKAN)
        assertTrue(backend is BackendUnavailableException)
        assertEquals(ComputeBackend.GPU_VULKAN, backend.backend)
    }

    @Test
    fun nativeErrorsSurviveAFailingDiagnosticsCall() {
        val broken = object : NativeTranscribeBridge by FakeTranscribeBridge() {
            override fun statusName(status: Int): String = error("unavailable")

            override fun lastError(): String = error("unavailable")

            override fun runtimeLastError(): String = error("unavailable")
        }
        assertEquals("run failed: KGGML_STATUS_6 (6)", broken.nativeError(TranscribeStatus.NATIVE_FAILURE, "run").message)
        val pcm = assertFailsWith<NativeFailureException> { broken.checkPcm(TranscribeStatus.NATIVE_FAILURE, "convert") }
        assertEquals("convert failed: KGGML_STATUS_6 (6)", pcm.message)
    }

    @Test
    fun checksPassOkAndThrowOtherwise() {
        val bridge = FakeTranscribeBridge()
        bridge.check(TranscribeStatus.OK, "run")
        bridge.checkPcm(TranscribeStatus.OK, "convert")
        assertFailsWith<InvalidInputException> { bridge.check(TranscribeStatus.INVALID_ARGUMENT, "run") }
        val pcm = assertFailsWith<InvalidInputException> { bridge.checkPcm(TranscribeStatus.INVALID_ARGUMENT, "convert") }
        assertTrue(pcm.message.orEmpty().contains("runtime:"), pcm.message)
    }
}
