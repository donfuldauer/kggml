# Consumer R8 / ProGuard rules shipped with the kggml-diffusion-tokenizer-umt5 AAR.
#
# kggml_diffusion_vocab_umt5_jni binds the native method of KggmlUmt5VocabJni by its JNI symbol name, so the class and its native method may not
# be renamed or removed by minification in the consuming app.
-keep class com.donfuldauer.kggml.diffusion.tokenizer.umt5.KggmlUmt5VocabJni { native <methods>; }
