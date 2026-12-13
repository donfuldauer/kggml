# Consumer R8 / ProGuard rules shipped with the kggml-diffusion-tokenizer-qwen AAR.
#
# kggml_diffusion_vocab_qwen_jni binds the native method of KggmlQwenVocabJni by its JNI symbol name, so the class and its native method may not
# be renamed or removed by minification in the consuming app.
-keep class com.donfuldauer.kggml.diffusion.tokenizer.qwen.KggmlQwenVocabJni { native <methods>; }
