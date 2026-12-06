package com.donfuldauer.kggml.runtime

/** JVM desktops have no device profiles: their hardware varies too much per machine for a measured table. */
internal actual fun platformDeviceKeys(): List<String> = emptyList()
