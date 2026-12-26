package com.donfuldauer.kggml.llama

import java.io.File

/** Writes the model asset of `AndroidAssetModelTest` (#418); run by the task `generateDeviceTestAssets`. */
internal object DeviceTestAssets {
    @JvmStatic
    fun main(args: Array<String>) {
        File(args.single(), "tiny.gguf").writeBytes(TinyLlamaModel.bytes())
    }
}
