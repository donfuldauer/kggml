#!/usr/bin/env bash
# Regression test for scripts/ci/check-jni-critical.sh with synthetic JNI sources (issue #139).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

HELPER='// kggml:jni-critical-helper begin
class CriticalArray {
public:
    CriticalArray(JNIEnv * env, jarray a) : env_(env), a_(a), d_(env->GetPrimitiveArrayCritical(a, nullptr)) {}
    ~CriticalArray() { if (d_ != nullptr) env_->ReleasePrimitiveArrayCritical(a_, d_, JNI_ABORT); }
private:
    JNIEnv * env_; jarray a_; void * d_;
};
// kggml:jni-critical-helper end'

# stage <case> <body>: <case>/kggml-whisper/native/jni/x_jni.cpp = helper + body (not a git work tree, so `find`).
stage() {
  local d="$T/$1/kggml-whisper/native/jni"
  mkdir -p "$d"
  printf '%s\n%s\n' "${HELPER}" "$2" >"$d/x_jni.cpp"
}
fails=0
expect() { # name want root
  local name="$1" want="$2"
  shift 2
  set +e
  "${REPO_ROOT}/scripts/ci/check-jni-critical.sh" "$@" >"$T/out" 2>&1
  local got=$?
  set -e
  if [[ $got -eq $want ]]; then echo "ok   $name (exit $got)"; else
    echo "FAIL $name: want $want got $got"
    cat "$T/out"
    fails=$((fails + 1))
  fi
}

stage helper-only 'void f(JNIEnv * env, jfloatArray a) { CriticalArray pin(env, a); }'
expect helper-only 0 "$T/helper-only"

stage comments '// Pinned with GetPrimitiveArrayCritical (zero-copy) via CriticalArray.
/* ReleasePrimitiveArrayCritical( is called by the helper */
/*
 * GetStringCritical( is never used.
 */
int g() { return 0; } // GetPrimitiveArrayCritical(x) in a trailing comment'
expect comments-ignored 0 "$T/comments"

stage raw-get 'void f(JNIEnv * env, jfloatArray a) { void * p = env->GetPrimitiveArrayCritical(a, nullptr); }'
expect raw-get-outside-helper 1 "$T/raw-get"

stage raw-release 'void f(JNIEnv * env, jfloatArray a, void * p) { env->ReleasePrimitiveArrayCritical(a, p, 0); }'
expect raw-release-outside-helper 1 "$T/raw-release"

stage raw-string 'void f(JNIEnv * env, jstring s) { const jchar * c = env->GetStringCritical(s, nullptr); }'
expect raw-string-critical 1 "$T/raw-string"

stage after-block '/* ok */ void f(JNIEnv * env, jfloatArray a) { env->GetPrimitiveArrayCritical(a, nullptr); }'
expect call-after-block-comment 1 "$T/after-block"

stage unbalanced '// kggml:jni-critical-helper begin
void f(JNIEnv * env, jfloatArray a) { env->GetPrimitiveArrayCritical(a, nullptr); }'
expect unbalanced-begin 1 "$T/unbalanced"

stage stray-end '// kggml:jni-critical-helper end'
expect stray-end 1 "$T/stray-end"

# A second JNI module with a raw call fails even when the first one is clean.
stage two-modules 'int g();'
mkdir -p "$T/two-modules/kggml-llama/native/jni"
echo 'void f(JNIEnv * env, jintArray a) { env->GetPrimitiveArrayCritical(a, nullptr); }' \
  >"$T/two-modules/kggml-llama/native/jni/y_jni.cpp"
expect second-module 1 "$T/two-modules"

# A raw call in a shared native header (kggml-*/native/shared/**, #146) outside the helper fails too.
stage shared-header 'int g();'
mkdir -p "$T/shared-header/kggml-runtime/native/shared/include/kggml"
echo 'inline void * pin(JNIEnv * env, jarray a) { return env->GetPrimitiveArrayCritical(a, nullptr); }' \
  >"$T/shared-header/kggml-runtime/native/shared/include/kggml/x.hpp"
expect shared-header 1 "$T/shared-header"

# #218: a PinnedArray must not be in scope at an inference call (pinned input blocks the ART GC for the whole call).
stage pin-across-inference 'jint f(JNIEnv * env, jfloatArray a, jint n) {
    PinnedArray pinned(env, a, JNI_ABORT);
    return kggml_whisper_transcribe(ctx, static_cast<const float *>(pinned.get()), n, nullptr);
}'
expect pin-across-inference 1 "$T/pin-across-inference"

stage pin-across-decode 'jint f(JNIEnv * env, jintArray a) {
    return jni_guard([&]() -> jint {
        if (a == nullptr) { return 1; }
        std::vector<std::unique_ptr<PinnedArray>> pins;
        return kggml_llama_decode (ctx, nullptr, 1, 0, 0, 1);
    });
}'
expect pin-across-decode-in-lambda 1 "$T/pin-across-decode"

# #297: the media entry point of the multimodal add-on (audio resampling, image decoding) is listed too.
stage pin-across-tokenize-media 'jint f(JNIEnv * env, jfloatArray a) {
    PinnedArray p(env, a, JNI_ABORT);
    return kggml_llama_mtmd_tokenize_media(mtmd, "x", &media, 1, 1, 1, &chunks);
}'
expect pin-across-tokenize-media 1 "$T/pin-across-tokenize-media"

stage pin-across-generate 'void f(JNIEnv * env, jbyteArray a) { PinnedArray p(env, a, 0); kggml_diffusion_generate(c, nullptr, &o); }'
expect pin-across-generate-one-line 1 "$T/pin-across-generate"

# #292: the ESRGAN upscaler's tiled inference and its model load.
stage pin-across-upscale 'jint f(JNIEnv * env, jbyteArray a) { PinnedArray p(env, a, 0); return kggml_upscaler_upscale(u, &v, nullptr, nullptr, nullptr, &o); }'
expect pin-across-upscale 1 "$T/pin-across-upscale"
stage pin-across-upscaler-create 'jint f(JNIEnv * env, jbyteArray a) { PinnedArray p(env, a, 0); return kggml_upscaler_create(&params, &u); }'
expect pin-across-upscaler-create 1 "$T/pin-across-upscaler-create"

# #402: transcribe.cpp's offline run, its streaming feed and its model load.
stage pin-across-transcribe-run 'jint f(JNIEnv * env, jfloatArray a) { PinnedArray p(env, a, JNI_ABORT); return kggml_transcribe_run(c, s, n, &params, &r); }'
expect pin-across-transcribe-run 1 "$T/pin-across-transcribe-run"
stage pin-across-transcribe-feed 'jint f(JNIEnv * env, jfloatArray a) { PinnedArray p(env, a, JNI_ABORT); return kggml_transcribe_stream_feed(c, s, n); }'
expect pin-across-transcribe-feed 1 "$T/pin-across-transcribe-feed"

# The one-shot converters resample a whole recording: seconds of work, not a bounded critical region.
stage pin-across-pcm-to-whisper 'jint f(JNIEnv * env, jshortArray a) { PinnedArray p(env, a, JNI_ABORT); return kggml_whisper_pcm_to_whisper(p.get(), 1, n, 2, 48000, 1, o, c, &w); }'
expect pin-across-pcm-to-whisper 1 "$T/pin-across-pcm-to-whisper"
stage pin-across-pcm-convert 'jint f(JNIEnv * env, jfloatArray a) { PinnedArray p(env, a, JNI_ABORT); return kggml_pcm_convert(p.get(), 0, n, 2, 48000, 16000, 1, o, c, &w); }'
expect pin-across-pcm-convert 1 "$T/pin-across-pcm-convert"

stage pin-call-next-line 'jint f(JNIEnv * env, jfloatArray a, jint n) {
    PinnedArray p(env, a, JNI_ABORT);
    return kggml_whisper_transcribe
        (ctx, static_cast<const float *>(p.get()), n, nullptr);
}'
expect pin-across-inference-paren-next-line 1 "$T/pin-call-next-line"

# A PinnedArray reference / pointer parameter is no pin: it must not leak into a later function.
stage pin-param 'void copy_out(const PinnedArray & p, PinnedArray* q) { bounded_work(p, q); }
jint f(const std::vector<float> & pcm) { return kggml_whisper_transcribe(ctx, pcm.data(), pcm.size(), nullptr); }'
expect pin-reference-parameter 0 "$T/pin-param"

# The pin is released (end of its block) before the inference call, braces in literals do not count, short bounded
# work under a pin is fine, and names in comments or longer identifiers are not calls.
stage pin-scoped 'jint f(JNIEnv * env, jfloatArray in, jfloatArray out) {
    jint status;
    {
        PinnedArray src(env, in, JNI_ABORT);
        PinnedArray dst(env, out, 0);
        const char * s = "}}"; const char c = '"'"'}'"'"';
        status = kggml_whisper_resampler_process(r, src.get(), 1, static_cast<float *>(dst.get()), 1, &n);
    }
    // kggml_whisper_transcribe() runs on a copy, never with PinnedArray held.
    std::vector<float> pcm(4);
    return my_kggml_whisper_transcribe_wrapper(pcm.data()) + kggml_whisper_transcribe(ctx, pcm.data(), 4, nullptr);
}'
expect pin-released-before-inference 0 "$T/pin-scoped"

mkdir -p "$T/empty"
expect no-jni-sources 1 "$T/empty"

# The repository itself passes.
expect repository 0

if [[ $fails -eq 0 ]]; then
  echo "check-jni-critical: all tests passed"
else
  echo "check-jni-critical: $fails failure(s)"
  exit 1
fi
