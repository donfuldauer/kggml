package com.donfuldauer.kggml.runtime

import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.alloc
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.toKString
import platform.posix.uname
import platform.posix.utsname

@OptIn(ExperimentalForeignApi::class) // uname(3).
internal actual fun platformDeviceKeys(): List<String> {
    val machine = memScoped {
        val info = alloc<utsname>()
        if (uname(info.ptr) == 0) info.machine.toKString() else null
    }
    return listOfNotNull(machine?.takeIf { it.isNotBlank() }?.let { "apple:machine:$it" })
}
