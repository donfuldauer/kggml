# Consumer R8 / ProGuard rules shipped with the kggml-transcribe-fastconformer AAR.
#
# kggml_transcribe_fastconformer_jni binds the native methods of KggmlTranscribeFastConformerJni by their JNI symbol
# names, so the class and its native methods may not be renamed or removed by minification in the consuming app.
-keep class com.donfuldauer.kggml.transcribe.fastconformer.KggmlTranscribeFastConformerJni { native <methods>; }
