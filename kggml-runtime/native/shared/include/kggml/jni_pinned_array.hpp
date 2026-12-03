// jni_pinned_array.hpp - INTERNAL, header-only RAII helper for zero-copy JNI primitive arrays, shared by the Kggml
// JNI bridges. Not a public header: never installed, reached through KGGML_SHARED_INCLUDE_DIR (kggml-common.cmake).
#pragma once

#include <jni.h>

namespace kggml::jni {

// kggml:jni-critical-helper begin
// The only place a JNI critical region may be opened: scripts/ci/check-jni-critical.sh fails on a raw
// Get/Release*Critical call anywhere else in kggml-*/native/{jni,shared}.
/// Pins a primitive Java array with GetPrimitiveArrayCritical and releases it with ReleasePrimitiveArrayCritical
/// (`release_mode`: 0, JNI_COMMIT or JNI_ABORT) on scope exit, on every path including exceptions.
///
/// While pinned the thread is in a JNI critical region: make no JNI calls and no callbacks into Java (other than
/// pinning / releasing further critical arrays) until every PinnedArray in scope is destroyed.
///
/// On ART a held critical region blocks garbage collection for the whole process, so a PinnedArray may only cover
/// short, bounded, non-blocking work (resampling / downmixing a buffer, a memcpy into a Java array). Never keep one
/// alive across inference (transcription, decode, image preprocessing / encode, generation, model loading): copy the
/// input into native memory with Get<Type>ArrayRegion instead (#218). scripts/ci/check-jni-critical.sh fails when a
/// PinnedArray is in scope at a direct call to one of those entry points (not one reached through a helper).
///
/// get() is NULL for a NULL array or when the JVM could not pin it (a pending OutOfMemoryError).
class PinnedArray {
public:
    PinnedArray(JNIEnv * env, jarray array, jint release_mode)
        : env_(env), array_(array), mode_(release_mode),
          data_(array != nullptr ? env->GetPrimitiveArrayCritical(array, nullptr) : nullptr) {}
    ~PinnedArray() {
        if (data_ != nullptr) env_->ReleasePrimitiveArrayCritical(array_, data_, mode_);
    }
    PinnedArray(const PinnedArray &) = delete;
    PinnedArray & operator=(const PinnedArray &) = delete;
    PinnedArray(PinnedArray &&) = delete;
    PinnedArray & operator=(PinnedArray &&) = delete;

    /// The pinned elements, or NULL (see the class comment).
    [[nodiscard]] void * get() const { return data_; }

private:
    JNIEnv * env_;
    jarray array_;
    jint mode_;
    void * data_;
};
// kggml:jni-critical-helper end

} // namespace kggml::jni
