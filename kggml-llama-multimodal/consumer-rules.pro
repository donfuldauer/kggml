# Consumer R8 / ProGuard rules shipped with the kggml-llama-multimodal AAR.
#
# kggml_llama_mtmd_jni binds the native methods of KggmlLlamaMtmdJni by their JNI symbol names, so the class and its
# native methods may not be renamed or removed by minification in the consuming app.
-keep class com.donfuldauer.kggml.llama.multimodal.KggmlLlamaMtmdJni { native <methods>; }
