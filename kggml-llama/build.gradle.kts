import com.donfuldauer.kggml.buildlogic.generatedDeviceTestAssets

plugins {
    // Shared engine build (kggml.kmp.engine, build-logic/): targets, `jni` source set, kggml-llama cinterop,
    // native helper tasks (buildNativeHost, nativeCtest, buildNativeAndroid) and native-backed test wiring,
    // all derived from the project name. Opt-in switches: -Pkggml.requireNative=true, -Pkggml.bundleNative=true.
    alias(libs.plugins.kggml.kmp.engine)
}

description = "Kggml llama.cpp text and vision-language engine (images with the kggml-llama-multimodal add-on)."

kotlin {
    android {
        // consumer-rules.pro (published by kggml.kmp.engine) keeps the JNI entry points (bound by symbol name from C++).
        namespace = "com.donfuldauer.kggml.llama"
    }
    sourceSets {
        // The vision tests of NativeLlamaEngineContract install the multimodal add-on (#450), its reasoning tests the agent
        // add-on (#407); the rest runs without them.
        commonTest.dependencies {
            implementation(project(":kggml-llama-multimodal"))
            implementation(project(":kggml-llama-agent"))
        }
    }
}

// #295: -Pkggml.test.vulkanAddonDir=<dir holding the desktop ggml-vulkan module> registers the desktop Vulkan add-on in
// jvmTest, and JvmNativeLlamaTest's GPU_VULKAN quantized KV cache test runs on it (CI Linux: Mesa lavapipe, which ggml
// only uses when GGML_VK_VISIBLE_DEVICES selects it). Relative paths are from the repository root.
tasks.named<Test>("jvmTest") {
    providers.gradleProperty("kggml.test.vulkanAddonDir").orNull?.let { arg -> rootProject.file(arg) }?.let { dir ->
        systemProperty("kggml.native.addons.path", dir.absolutePath)
        systemProperty("kggml.test.expectVulkanAddon", "true")
        environment("GGML_VK_VISIBLE_DEVICES", providers.gradleProperty("kggml.test.vulkanDevices").getOrElse("0"))
        inputs.files(fileTree(dir)).withPropertyName("vulkanAddonDir").withPathSensitivity(PathSensitivity.RELATIVE)
    }
}

// The tiny model of AndroidAssetModelTest, an uncompressed asset of the device-test APK (issue #418).
generatedDeviceTestAssets(mainClass = "com.donfuldauer.kggml.llama.DeviceTestAssets", uncompressed = "gguf")
