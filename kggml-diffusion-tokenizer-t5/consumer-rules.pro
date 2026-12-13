# Consumer R8 / ProGuard rules shipped with the kggml-diffusion-tokenizer-t5 AAR.
#
# kggml_diffusion_vocab_t5_jni binds the native method of KggmlT5VocabJni by its JNI symbol name, so the class and its native method may not
# be renamed or removed by minification in the consuming app.
-keep class com.donfuldauer.kggml.diffusion.tokenizer.t5.KggmlT5VocabJni { native <methods>; }
