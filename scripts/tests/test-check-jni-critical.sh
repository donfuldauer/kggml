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
