// jni_pcm_slices.hpp - INTERNAL, header-only PCM conversion of Java arrays of any length, shared by the Kggml JNI
// bridges. Not a public header: never installed, reached through KGGML_SHARED_INCLUDE_DIR (kggml-common.cmake).
#pragma once

#include <jni.h>

#include "kggml_runtime.h" // kggml_status

#include <algorithm>
#include <cstddef>
#include <vector>

namespace kggml::jni {

/// Interleaved samples converted per slice (~0.7 s of 48 kHz stereo).
inline constexpr jint kPcmSliceSamples = 65536;

inline void read_samples(JNIEnv * env, jfloatArray in, jint offset, jint count, std::vector<jfloat> & to) {
    env->GetFloatArrayRegion(in, offset, count, to.data());
}

inline void read_samples(JNIEnv * env, jshortArray in, jint offset, jint count, std::vector<jshort> & to) {
    env->GetShortArrayRegion(in, offset, count, to.data());
}

/// Feeds `frames` interleaved frames of `in` to a streaming resampler and writes its output into `out`, starting at
/// `out[0]`; `produced` receives the frames written.
///
/// The arrays are copied slice by slice (Get/Set<Type>ArrayRegion) and never pinned: a JNI critical region held for a
/// whole recording would block the garbage collection of the process for seconds. The resampler is stateful, so the
/// output is bit-identical to one process() call with all frames, and so is a failure: if `out` is smaller than the
/// bound for all frames, nothing is consumed, BUFFER_TOO_SMALL is returned and `produced` receives that bound.
///
/// `max_output(frames, size_t * bound)` and `process(in, frames, out, capacity, size_t * written)` are the resampler's
/// C functions. The caller has checked 0 <= frames, 0 < channels and frames * channels <= length of `in`.
template <typename Sample, typename Array, typename MaxOutput, typename Process>
kggml_status resample_in_slices(JNIEnv * env, Array in, jint frames, jint channels, jfloatArray out,
                                const MaxOutput & max_output, const Process & process, size_t & produced) {
    produced = 0;
    const auto capacity = static_cast<size_t>(env->GetArrayLength(out));
    size_t bound = 0;
    kggml_status status = max_output(static_cast<size_t>(frames), &bound);
    if (status != KGGML_STATUS_OK) return status;

    const jint slice_frames = std::min(frames, std::max(jint{1}, kPcmSliceSamples / channels));
    std::vector<Sample> input(static_cast<size_t>(slice_frames) * static_cast<size_t>(channels) + 1); // never empty
    if (capacity < bound) {
        // Rejected before any sample is read; process() reports the bound and records the message.
        return process(input.data(), static_cast<size_t>(frames), nullptr, capacity, &produced);
    }
    std::vector<float> output;
    size_t written = 0;
    for (jint done = 0; done < frames;) {
        const jint n = std::min(slice_frames, frames - done);
        read_samples(env, in, done * channels, n * channels, input);
        status = max_output(static_cast<size_t>(n), &bound);
        if (status != KGGML_STATUS_OK) return status;
        output.resize(std::max(output.size(), bound));
        size_t got = 0;
        status = process(input.data(), static_cast<size_t>(n), output.data(), output.size(), &got);
        if (status != KGGML_STATUS_OK) return status;
        if (got > capacity - written) return KGGML_STATUS_NATIVE_FAILURE; // never: the bound above covers every slice
        if (got > 0) {
            env->SetFloatArrayRegion(out, static_cast<jsize>(written), static_cast<jsize>(got), output.data());
        }
        written += got;
        done += n;
    }
    produced = written;
    return KGGML_STATUS_OK;
}

/// Writes the tail `flush(out, capacity, size_t * written)` emits (at most `max_output(0)` frames) into `out` from
/// `offset`; `produced` receives the frames written.
template <typename MaxOutput, typename Flush>
kggml_status flush_resampler(JNIEnv * env, jfloatArray out, size_t offset, const MaxOutput & max_output,
                             const Flush & flush, size_t & produced) {
    produced = 0;
    size_t bound = 0;
    kggml_status status = max_output(size_t{0}, &bound);
    if (status != KGGML_STATUS_OK) return status;
    std::vector<float> tail(bound + 1); // never empty
    size_t got = 0;
    status = flush(tail.data(), tail.size(), &got);
    if (status != KGGML_STATUS_OK) return status;
    const auto capacity = static_cast<size_t>(env->GetArrayLength(out));
    if (offset > capacity || got > capacity - offset) return KGGML_STATUS_NATIVE_FAILURE; // never: see the caller
    if (got > 0) env->SetFloatArrayRegion(out, static_cast<jsize>(offset), static_cast<jsize>(got), tail.data());
    produced = got;
    return KGGML_STATUS_OK;
}

} // namespace kggml::jni
