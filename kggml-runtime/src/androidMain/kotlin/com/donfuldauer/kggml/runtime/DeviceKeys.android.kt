package com.donfuldauer.kggml.runtime

import android.os.Build

internal actual fun platformDeviceKeys(): List<String> = buildList {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        Build.SOC_MODEL.takeIf(::isKnown)?.let { add("android:soc:$it") }
    }
    Build.BOARD.takeIf(::isKnown)?.let { add("android:board:$it") }
}

private fun isKnown(value: String?): Boolean = !value.isNullOrBlank() && !value.equals(Build.UNKNOWN, ignoreCase = true)
