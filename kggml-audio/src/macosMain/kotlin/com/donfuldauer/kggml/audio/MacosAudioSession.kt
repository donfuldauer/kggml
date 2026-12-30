package com.donfuldauer.kggml.audio

internal actual fun appleSessionControl(): AudioSessionControl = MacosAudioSession

/**
 * macOS has no `AVAudioSession`: nothing to configure, activate or interrupt. Microphone consent (TCC) is asked by the
 * system on the first capture; until it is granted the input delivers silence (module README).
 */
internal object MacosAudioSession : AudioSessionControl {
    override fun recordPermission(): RecordPermission = RecordPermission.GRANTED

    override fun activate(mode: AppleAudioSession) = Unit

    override fun deactivate() = Unit

    override fun observeInterruptions(onBegan: () -> Unit): AutoCloseable = AutoCloseable {}

    override fun observeMediaServicesReset(onReset: () -> Unit): AutoCloseable = AutoCloseable {}
}
