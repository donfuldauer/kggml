package com.donfuldauer.kggml.core

import android.os.Build

internal actual fun spinWaitHint() {
    // Thread.onSpinWait() is only in the Android API from level 33; below that the loop spins unhinted until
    // spinUntil() starts yielding.
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) Thread.onSpinWait()
}

internal actual fun yieldThread() {
    Thread.yield()
}
