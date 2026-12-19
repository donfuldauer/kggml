# Consumer R8 / ProGuard rules shipped with the kggml-transcribe AAR.
#
# kggml_transcribe_jni binds the native methods of KggmlTranscribeJni by their JNI symbol names; they may not be
# renamed or removed by minification in the consuming app.
-keep class com.donfuldauer.kggml.transcribe.KggmlTranscribeJni { native <methods>; }
