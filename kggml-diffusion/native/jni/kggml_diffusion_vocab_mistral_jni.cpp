// kggml_diffusion_vocab_mistral_jni.cpp - JNI entry of kggml-diffusion-tokenizer-mistral (#450): the address of
// libkggml_diffusion_vocab_mistral's static vocabulary data, which the Kotlin add-on hands to the engine
// (kggml_diffusion_register_vocab()). The data stays valid while the library is loaded, i.e. for the process.
#include "kggml_diffusion_vocab_addons.h"

#include <jni.h>

#include <cstdint>

extern "C" JNIEXPORT jlong JNICALL
Java_com_donfuldauer_kggml_diffusion_tokenizer_mistral_KggmlMistralVocabJni_nativeData(JNIEnv * /*env*/,
                                                                                       jclass /*cls*/) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the address crosses JNI as a jlong
    return static_cast<jlong>(reinterpret_cast<std::uintptr_t>(kggml_diffusion_vocab_mistral()));
}
