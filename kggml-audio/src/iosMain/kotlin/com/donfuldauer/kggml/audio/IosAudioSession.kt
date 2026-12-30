package com.donfuldauer.kggml.audio

import kotlinx.cinterop.BetaInteropApi
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.ObjCObjectVar
import kotlinx.cinterop.alloc
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.value
import platform.AVFAudio.AVAudioSession
import platform.AVFAudio.AVAudioSessionCategoryPlayAndRecord
import platform.AVFAudio.AVAudioSessionCategoryRecord
import platform.AVFAudio.AVAudioSessionInterruptionNotification
import platform.AVFAudio.AVAudioSessionInterruptionTypeKey
import platform.AVFAudio.AVAudioSessionMediaServicesWereResetNotification
import platform.AVFAudio.AVAudioSessionModeDefault
import platform.AVFAudio.AVAudioSessionModeMeasurement
import platform.AVFAudio.setActive
import platform.Foundation.NSError
import platform.Foundation.NSNotificationCenter
import platform.Foundation.NSNumber
import platform.Foundation.NSOperationQueue
import platform.Foundation.valueForKey

internal actual fun appleSessionControl(): AudioSessionControl = sharedSession

/** The process has one `AVAudioSession`, so its captures share one use count (#528). */
private val sharedSession = SharedAudioSession(IosAudioSession)

/** `AVAudioSession.sharedInstance()` as [AudioSessionControl]. */
@OptIn(ExperimentalForeignApi::class, BetaInteropApi::class) // NSError out-parameters.
internal object IosAudioSession : AudioSessionControl {
    private val session: AVAudioSession get() = AVAudioSession.sharedInstance()

    override fun recordPermission(): RecordPermission = recordPermissionOf(readRecordPermission())

    override fun activate(mode: AppleAudioSession) {
        val (category, sessionMode, options) = when (mode) {
            AppleAudioSession.RECORD -> Triple(AVAudioSessionCategoryRecord, AVAudioSessionModeMeasurement, DUCK_OTHERS)
            AppleAudioSession.PLAY_AND_RECORD -> Triple(
                AVAudioSessionCategoryPlayAndRecord,
                AVAudioSessionModeDefault,
                DEFAULT_TO_SPEAKER or ALLOW_BLUETOOTH_HFP or DUCK_OTHERS,
            )
            AppleAudioSession.UNMANAGED -> error("UNMANAGED sessions are never activated by the library")
        }
        memScoped {
            val error = alloc<ObjCObjectVar<NSError?>>()
            if (!session.setCategory(category, sessionMode, options, error.ptr)) {
                throw AudioCaptureException(
                    AudioCaptureException.Reason.UNAVAILABLE,
                    "AVAudioSession rejected the $mode configuration: ${error.value?.localizedDescription}",
                )
            }
            if (!session.setActive(true, error.ptr)) {
                throw AudioCaptureException(
                    AudioCaptureException.Reason.UNAVAILABLE,
                    "AVAudioSession could not be activated (another app may hold it): " +
                        "${error.value?.localizedDescription}",
                )
            }
        }
    }

    override fun deactivate() {
        // Best effort: the session stays active only when another part of the app still uses it.
        val _ = session.setActive(false, withOptions = NOTIFY_OTHERS_ON_DEACTIVATION, error = null)
    }

    override fun observeInterruptions(onBegan: () -> Unit): AutoCloseable {
        val center = NSNotificationCenter.defaultCenter
        val token = center.addObserverForName(
            AVAudioSessionInterruptionNotification,
            session,
            null as NSOperationQueue?,
        ) { notification ->
            val type = notification?.userInfo?.get(AVAudioSessionInterruptionTypeKey)
            if (unsignedValueOf(type) == INTERRUPTION_BEGAN) onBegan()
        }
        return AutoCloseable { center.removeObserver(token) }
    }

    override fun observeMediaServicesReset(onReset: () -> Unit): AutoCloseable {
        val center = NSNotificationCenter.defaultCenter
        val token = center.addObserverForName(
            AVAudioSessionMediaServicesWereResetNotification,
            session,
            null as NSOperationQueue?,
        ) { _ -> onReset() }
        return AutoCloseable { center.removeObserver(token) }
    }

    /**
     * The record permission's raw value. Read by key-value coding from `AVAudioSession.recordPermission` (deprecated
     * since iOS 17 in favour of `AVAudioApplication.recordPermission`, with the same values, and still answered), the
     * only call that works on every supported iOS version; isolated here.
     */
    private fun readRecordPermission(): ULong? = unsignedValueOf(session.valueForKey("recordPermission"))

    private fun unsignedValueOf(value: Any?): ULong? = when (value) {
        is NSNumber -> value.unsignedLongValue
        is Number -> value.toLong().toULong()
        else -> null
    }

    // AVAudioSessionCategoryOptions / AVAudioSessionSetActiveOptions raw values (NS_OPTIONS). ALLOW_BLUETOOTH_HFP is
    // AVAudioSessionCategoryOptionAllowBluetooth, renamed AllowBluetoothHFP in the iOS 26 SDK.
    private const val DUCK_OTHERS = 0x2uL
    private const val ALLOW_BLUETOOTH_HFP = 0x4uL
    private const val DEFAULT_TO_SPEAKER = 0x8uL
    private const val NOTIFY_OTHERS_ON_DEACTIVATION = 0x1uL

    // AVAudioSessionInterruptionTypeBegan.
    private const val INTERRUPTION_BEGAN = 1uL
}
