import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Android host app for the :kggml-benchmark device test (unpublished). Sauce Labs Espresso runs need an application APK
// (`espresso.app`) and a separate test APK (`espresso.testApp`): a library's self-instrumenting test APK is rejected
// ("expected to be an app, but it's actually a testApp"). The app itself only shows a label; the benchmark runs in its
// instrumentation test (src/androidTest), which drives :kggml-benchmark inside the app's process.
//
//   ./gradlew :kggml-benchmark-app:assembleDebug :kggml-benchmark-app:assembleDebugAndroidTest -Pkggml.bundleNative=true
//   -> build/outputs/apk/debug/kggml-benchmark-app-debug.apk + androidTest/debug/kggml-benchmark-app-debug-androidTest.apk
//
// AGP is on the build classpath through build-logic, so the plugin is applied without a version (AGP 9 built-in Kotlin).
plugins {
    id("com.android.application")
}

val jvmTargetVersion: String = libs.versions.jvmTarget.get()

android {
    namespace = "com.donfuldauer.kggml.benchmark.app"
    compileSdk = libs.versions.android.compileSdk.get().toInt()
    defaultConfig {
        applicationId = "com.donfuldauer.kggml.benchmark.app"
        minSdk = libs.versions.android.minSdk.get().toInt()
        targetSdk = libs.versions.android.compileSdk.get().toInt()
        versionCode = 1
        versionName = "1"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.toVersion(jvmTargetVersion)
        targetCompatibility = JavaVersion.toVersion(jvmTargetVersion)
    }
    packaging {
        // Every ABI's native libraries stay in the APK: Sauce Labs devices are arm64-v8a, its emulators x86_64.
        jniLibs.useLegacyPackaging = false
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.fromTarget(jvmTargetVersion))
    }
}

dependencies {
    implementation(project(":kggml-benchmark"))

    androidTestImplementation(libs.junit4)
    androidTestImplementation(libs.kotlin.test.junit)
    androidTestImplementation(libs.kotlinx.coroutines.core)
    androidTestImplementation(libs.androidx.test.core)
    androidTestImplementation(libs.androidx.test.runner)
    androidTestImplementation(libs.androidx.test.ext.junit)
}
