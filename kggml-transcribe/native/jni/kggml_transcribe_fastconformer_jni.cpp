// kggml_transcribe_fastconformer_jni.cpp - JNI bridge between
// com.donfuldauer.kggml.transcribe.fastconformer.KggmlTranscribeFastConformerJni (Android + JVM Desktop) and the C ABI
// of the FastConformer add-on (kggml_transcribe_fastconformer.h, #403).
//
// Every entry point is extern "C" and catches everything, so no C++ exception crosses into the JVM. A failed install
// reports a kggml_status; its message is kggml_transcribe_last_error() of the same thread, which Kotlin reads through
// the engine's own bridge (KggmlTranscribeJni.nativeLastError). This library links kggml_transcribe_fastconformer and
// kggml_transcribe dynamically.

#include <jni.h>

#include "kggml_transcribe.h"
#include "kggml_transcribe_fastconformer.h"

#define KGGML_JNI(name) Java_com_donfuldauer_kggml_transcribe_fastconformer_KggmlTranscribeFastConformerJni_##name

extern "C" {

JNIEXPORT jint JNICALL KGGML_JNI(nativeInstall)(JNIEnv *, jclass) {
    try {
        return static_cast<jint>(kggml_transcribe_fastconformer_install());
    } catch (...) {
        return KGGML_STATUS_UNKNOWN;
    }
}

JNIEXPORT jstring JNICALL KGGML_JNI(nativeVersion)(JNIEnv * env, jclass) {
    try {
        // A static ASCII string (the Kggml version), valid modified UTF-8.
        return env->NewStringUTF(kggml_transcribe_fastconformer_version());
    } catch (...) {
        return nullptr;
    }
}

} // extern "C"
