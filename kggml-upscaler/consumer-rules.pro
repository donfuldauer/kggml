# Consumer R8 / ProGuard rules shipped with the kggml-upscaler AAR.
#
# kggml_upscaler_jni calls back into Kotlin by name during an upscale
# (GetMethodID(listener class, "onProgress", "(IIF)V")), and binds the native methods of KggmlUpscalerJni by their
# JNI symbol names. Neither may be renamed or removed by minification in the consuming app.
-keep class com.donfuldauer.kggml.upscaler.KggmlUpscalerJni { native <methods>; }
-keep interface com.donfuldauer.kggml.upscaler.UpscaleProgressListener { *; }
-keep class * implements com.donfuldauer.kggml.upscaler.UpscaleProgressListener {
    void onProgress(int, int, float);
}
