// tiny_model.cpp - see tiny_model.hpp.
#include "tiny_model.hpp"

#include "ggml.h"
#include "gguf.h"

#if defined(KGGML_TINY_MODEL_STANDALONE)
#    include <filesystem>
#else
#    include <gtest/gtest.h>
#endif

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#    include <process.h>
#    define KGGML_GETPID _getpid
#else
#    include <unistd.h>
#    define KGGML_GETPID getpid
#endif

namespace kggml::test {
namespace {

constexpr int32_t kHeads = 2; // per-head size 16 (kTinyEmbd / kHeads); the head-32 variant has one head
constexpr int32_t kFf = 64;
constexpr int32_t kLayers = 1;

// llama_token_type (llama.h)
constexpr int32_t kTypeNormal = 1;
constexpr int32_t kTypeUnknown = 2;
constexpr int32_t kTypeControl = 3;
constexpr int32_t kTypeByte = 6;

std::string temp_path(const char * stem, const char * ext) {
#if defined(KGGML_TINY_MODEL_STANDALONE) // the fuzz targets (tests/fuzz), which do not link GoogleTest
    const std::string dir = (std::filesystem::temp_directory_path() / "").string();
#else
    const std::string dir = ::testing::TempDir();
#endif
    return dir + stem + std::to_string(KGGML_GETPID()) + ext;
}

/// Deterministic xorshift weights in [-scale, scale].
struct Rng {
    uint32_t s;
    float next(float scale) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return (static_cast<float>(s & 0xFFFFFF) / static_cast<float>(0xFFFFFF) * 2.0f - 1.0f) * scale;
    }
};

/// The tiny SentencePiece vocabulary with byte fallback (kTinyVocab tokens, see tiny_model.hpp) and its special
/// token KVs, appended in this order (the tiny model's byte layout depends on it).
/// With `pair_specials` it separates sentence pairs the way BERT-style vocabularies do (EOS and SEP added).
void set_spm_vocab(struct gguf_context * gguf, bool incompatible = false, bool pair_specials = false) {
    std::vector<std::string> tokens;
    std::vector<float> scores;
    std::vector<int32_t> types;
    auto add = [&](std::string piece, float score, int32_t type) {
        tokens.push_back(std::move(piece));
        scores.push_back(score);
        types.push_back(type);
    };
    add("<unk>", 0.0f, kTypeUnknown);
    add("<s>", 0.0f, kTypeControl);
    add("</s>", 0.0f, kTypeControl);
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        add(buf, 0.0f, kTypeByte);
    }
    add("\xE2\x96\x81", -1.0f, kTypeNormal); // "▁" (U+2581)
    for (char c = 'a'; c <= 'z'; ++c) {
        // The incompatible draft (#299) spells token 260 "A": same length, another text.
        add(std::string(1, incompatible && c == 'a' ? 'A' : c), -2.0f, kTypeNormal);
    }
    add("\xE2\x96\x81"
        "ab",
        -0.5f, kTypeNormal);
    add("\xE2\x96\x81"
        "z",
        -0.5f, kTypeNormal);
    if (static_cast<int32_t>(tokens.size()) != kTinyVocab) throw std::logic_error("tiny vocab size mismatch");

    std::vector<const char *> token_ptrs;
    for (const auto & t : tokens) token_ptrs.push_back(t.c_str());
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(gguf, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(gguf, "tokenizer.ggml.bos_token_id", kTinyBos);
    gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", kTinyEos);
    gguf_set_val_bool(gguf, "tokenizer.ggml.add_bos_token", true);
    gguf_set_val_bool(gguf, "tokenizer.ggml.add_eos_token", pair_specials);
    if (pair_specials) {
        gguf_set_val_u32(gguf, "tokenizer.ggml.seperator_token_id", kTinyEos); // sic, the key's spelling
        gguf_set_val_bool(gguf, "tokenizer.ggml.add_sep_token", true);
    }
}

/// The tiny model; with `chat_template` != NULL plus a `tokenizer.chat_template` KV (see tiny_chat_model_path()), with
/// `heads` = 1 the head-32 variant (see tiny_head32_model_path()), with another `variant` a draft model (#299).
std::string write_tiny_model(const char * chat_template, int32_t heads = kHeads,
                             TinyVariant variant = TinyVariant::BASE) {
    const char * stem = chat_template != nullptr                     ? "kggml-llama-tiny-chat-"
                        : heads != kHeads                            ? "kggml-llama-tiny-head32-"
                        : variant == TinyVariant::ALT_WEIGHTS        ? "kggml-llama-tiny-alt-"
                        : variant == TinyVariant::INCOMPATIBLE_VOCAB ? "kggml-llama-tiny-incompatible-"
                        : variant == TinyVariant::NON_CAUSAL         ? "kggml-llama-tiny-non-causal-"
                                                                     : "kggml-llama-tiny-";
    const std::string path = temp_path(stem, ".gguf");
    const int32_t heads_kv = heads;

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "llama");
    gguf_set_val_str(gguf, "general.name", "kggml-tiny-llama");
    gguf_set_val_u32(gguf, "general.file_type", 0); // ALL_F32
    gguf_set_val_u32(gguf, "llama.context_length", kTinyCtxTrain);
    gguf_set_val_u32(gguf, "llama.embedding_length", kTinyEmbd);
    gguf_set_val_u32(gguf, "llama.block_count", kLayers);
    gguf_set_val_u32(gguf, "llama.feed_forward_length", kFf);
    gguf_set_val_u32(gguf, "llama.attention.head_count", static_cast<uint32_t>(heads));
    gguf_set_val_u32(gguf, "llama.attention.head_count_kv", static_cast<uint32_t>(heads_kv));
    gguf_set_val_f32(gguf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gguf, "llama.rope.dimension_count", static_cast<uint32_t>(kTinyEmbd / heads));
    gguf_set_val_f32(gguf, "llama.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gguf, "llama.vocab_size", kTinyVocab);
    if (variant == TinyVariant::NON_CAUSAL) gguf_set_val_bool(gguf, "llama.attention.causal", false);

    set_spm_vocab(gguf, variant == TinyVariant::INCOMPATIBLE_VOCAB);
    if (chat_template != nullptr) {
        // Appended LAST, after every other KV (gguf keeps insertion order). See tiny_chat_model_path() in
        // tiny_model.hpp for the exact byte layout the Kotlin port (TinyLlamaModel.bytes(chatTemplate)) mirrors.
        gguf_set_val_str(gguf, "tokenizer.chat_template", chat_template);
    }

    // Tensors (F32). ggml ne0 is the input dimension.
    const int32_t n_embd_kv = kTinyEmbd / heads * heads_kv; // kTinyEmbd for both variants: the same tensors
    ggml_init_params ip{};
    ip.mem_size = 4 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    Rng rng{0x9E3779B9u};
    Rng alt{kTinyAltSeed}; // the ALT_WEIGHTS variant's feed-forward weights
    auto tensor = [&](const char * name, int64_t ne0, int64_t ne1, bool norm) {
        ggml_tensor * t =
            ne1 > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        auto * d = static_cast<float *>(t->data);
        const bool perturbed = variant == TinyVariant::ALT_WEIGHTS && std::strncmp(name, "blk.0.ffn_", 10) == 0;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            d[i] = norm ? 1.0f : rng.next(0.5f);
            if (perturbed) d[i] += alt.next(kTinyAltScale);
        }
        gguf_add_tensor(gguf, t);
    };
    tensor("token_embd.weight", kTinyEmbd, kTinyVocab, false);
    tensor("output_norm.weight", kTinyEmbd, 0, true);
    tensor("output.weight", kTinyEmbd, kTinyVocab, false);
    tensor("blk.0.attn_norm.weight", kTinyEmbd, 0, true);
    tensor("blk.0.attn_q.weight", kTinyEmbd, kTinyEmbd, false);
    tensor("blk.0.attn_k.weight", kTinyEmbd, n_embd_kv, false);
    tensor("blk.0.attn_v.weight", kTinyEmbd, n_embd_kv, false);
    tensor("blk.0.attn_output.weight", kTinyEmbd, kTinyEmbd, false);
    tensor("blk.0.ffn_norm.weight", kTinyEmbd, 0, true);
    tensor("blk.0.ffn_gate.weight", kTinyEmbd, kFf, false);
    tensor("blk.0.ffn_down.weight", kFf, kTinyEmbd, false);
    tensor("blk.0.ffn_up.weight", kTinyEmbd, kFf, false);

    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gguf);
    if (!ok) throw std::runtime_error("could not write " + path);
    return path;
}

/// The tiny Qwen2-architecture model (see tiny_qwen2_model_path()).
std::string write_tiny_qwen2_model() {
    const std::string path = temp_path("kggml-llama-tiny-qwen2-", ".gguf");

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "qwen2");
    gguf_set_val_str(gguf, "general.name", "kggml-tiny-qwen2");
    gguf_set_val_u32(gguf, "general.file_type", 0); // ALL_F32
    gguf_set_val_u32(gguf, "qwen2.context_length", kTinyQwen2CtxTrain);
    gguf_set_val_u32(gguf, "qwen2.embedding_length", kTinyQwen2Embd);
    gguf_set_val_u32(gguf, "qwen2.block_count", kTinyQwen2Layers);
    gguf_set_val_u32(gguf, "qwen2.feed_forward_length", kTinyQwen2Ff);
    gguf_set_val_u32(gguf, "qwen2.attention.head_count", kTinyQwen2Heads);
    gguf_set_val_u32(gguf, "qwen2.attention.head_count_kv", kTinyQwen2HeadsKv);
    gguf_set_val_f32(gguf, "qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_u32(gguf, "qwen2.rope.dimension_count", kTinyQwen2Embd / kTinyQwen2Heads);
    gguf_set_val_f32(gguf, "qwen2.rope.freq_base", 1000000.0f);
    gguf_set_val_u32(gguf, "qwen2.vocab_size", kTinyVocab);
    set_spm_vocab(gguf);

    const int32_t n_embd_kv = kTinyQwen2Embd / kTinyQwen2Heads * kTinyQwen2HeadsKv;
    ggml_init_params ip{};
    ip.mem_size = 4 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    Rng rng{0x2545F491u};
    // offset + uniform [-scale, scale]; scale 0 with offset 1 is a norm weight.
    auto tensor = [&](const std::string & name, int64_t ne0, int64_t ne1, float scale, float offset) {
        ggml_tensor * t =
            ne1 > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        auto * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = offset + (scale != 0.0f ? rng.next(scale) : 0.0f);
        gguf_add_tensor(gguf, t);
    };
    tensor("token_embd.weight", kTinyQwen2Embd, kTinyVocab, 1.0f, 0.0f);
    tensor("output_norm.weight", kTinyQwen2Embd, 0, 0.0f, 1.0f);
    // No output.weight: tied to token_embd, as in Qwen2.5-0.5B.
    for (int32_t il = 0; il < kTinyQwen2Layers; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        tensor(b + "attn_norm.weight", kTinyQwen2Embd, 0, 0.0f, 1.0f);
        tensor(b + "attn_q.weight", kTinyQwen2Embd, kTinyQwen2Embd, 0.25f, 0.0f);
        tensor(b + "attn_q.bias", kTinyQwen2Embd, 0, 0.5f, 0.0f);
        tensor(b + "attn_k.weight", kTinyQwen2Embd, n_embd_kv, 0.25f, 0.0f);
        // Qwen2's K projection has large biases, so attention scores are large and sharply peaked: the regime in
        // which the F16 rounding of the two attention paths differs most.
        tensor(b + "attn_k.bias", n_embd_kv, 0, 4.0f, 0.0f);
        tensor(b + "attn_v.weight", kTinyQwen2Embd, n_embd_kv, 0.25f, 0.0f);
        tensor(b + "attn_v.bias", n_embd_kv, 0, 0.5f, 0.0f);
        tensor(b + "attn_output.weight", kTinyQwen2Embd, kTinyQwen2Embd, 0.15f, 0.0f);
        tensor(b + "ffn_norm.weight", kTinyQwen2Embd, 0, 0.0f, 1.0f);
        tensor(b + "ffn_gate.weight", kTinyQwen2Embd, kTinyQwen2Ff, 0.15f, 0.0f);
        tensor(b + "ffn_down.weight", kTinyQwen2Ff, kTinyQwen2Embd, 0.15f, 0.0f);
        tensor(b + "ffn_up.weight", kTinyQwen2Embd, kTinyQwen2Ff, 0.15f, 0.0f);
    }

    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gguf);
    if (!ok) throw std::runtime_error("could not write " + path);
    return path;
}

/// The tiny recurrent model (see tiny_mamba_model_path()); ported tensor for tensor by TinyMambaModel.bytes().
std::string write_tiny_mamba_model() {
    const std::string path = temp_path("kggml-llama-tiny-mamba-", ".gguf");

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "mamba");
    gguf_set_val_str(gguf, "general.name", "kggml-tiny-mamba");
    gguf_set_val_u32(gguf, "general.file_type", 0); // ALL_F32
    gguf_set_val_u32(gguf, "mamba.context_length", kTinyCtxTrain);
    gguf_set_val_u32(gguf, "mamba.embedding_length", kTinyEmbd);
    gguf_set_val_u32(gguf, "mamba.block_count", 1);
    gguf_set_val_u32(gguf, "mamba.ssm.conv_kernel", kTinyMambaConv);
    gguf_set_val_u32(gguf, "mamba.ssm.inner_size", kTinyMambaInner);
    gguf_set_val_u32(gguf, "mamba.ssm.state_size", kTinyMambaState);
    gguf_set_val_u32(gguf, "mamba.ssm.time_step_rank", kTinyMambaDtRank);
    gguf_set_val_f32(gguf, "mamba.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gguf, "mamba.vocab_size", kTinyVocab);
    set_spm_vocab(gguf);

    ggml_init_params ip{};
    ip.mem_size = 4 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    Rng rng{0x6A09E667u};
    // offset + uniform [-scale, scale]; scale 0 with offset 1 is a norm weight.
    auto tensor = [&](const char * name, int64_t ne0, int64_t ne1, float scale, float offset) {
        ggml_tensor * t =
            ne1 > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        auto * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = offset + (scale != 0.0f ? rng.next(scale) : 0.0f);
        gguf_add_tensor(gguf, t);
    };
    tensor("token_embd.weight", kTinyEmbd, kTinyVocab, 0.5f, 0.0f);
    tensor("output_norm.weight", kTinyEmbd, 0, 0.0f, 1.0f);
    tensor("output.weight", kTinyEmbd, kTinyVocab, 0.5f, 0.0f);
    tensor("blk.0.attn_norm.weight", kTinyEmbd, 0, 0.0f, 1.0f);
    tensor("blk.0.ssm_in.weight", kTinyEmbd, 2 * kTinyMambaInner, 0.25f, 0.0f);
    tensor("blk.0.ssm_conv1d.weight", kTinyMambaConv, kTinyMambaInner, 0.25f, 0.0f);
    tensor("blk.0.ssm_conv1d.bias", kTinyMambaInner, 0, 0.1f, 0.0f);
    tensor("blk.0.ssm_x.weight", kTinyMambaInner, kTinyMambaDtRank + 2 * kTinyMambaState, 0.25f, 0.0f);
    tensor("blk.0.ssm_dt.weight", kTinyMambaDtRank, kTinyMambaInner, 0.25f, 0.0f);
    tensor("blk.0.ssm_dt.bias", kTinyMambaInner, 0, 0.1f, 0.0f);
    tensor("blk.0.ssm_a", kTinyMambaState, kTinyMambaInner, 0.5f, -1.0f); // A = -exp(A_log): negative
    tensor("blk.0.ssm_d", kTinyMambaInner, 0, 0.0f, 1.0f);
    tensor("blk.0.ssm_out.weight", kTinyMambaInner, kTinyEmbd, 0.25f, 0.0f);

    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gguf);
    if (!ok) throw std::runtime_error("could not write " + path);
    return path;
}

/// The tiny GPT-2 (see tiny_gpt2_model_path()); ported tensor for tensor by TinyGpt2Model.bytes().
std::string write_tiny_gpt2_model() {
    const std::string path = temp_path("kggml-llama-tiny-gpt2-", ".gguf");

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "gpt2");
    gguf_set_val_str(gguf, "general.name", "kggml-tiny-gpt2");
    gguf_set_val_u32(gguf, "general.file_type", 0); // ALL_F32
    gguf_set_val_u32(gguf, "gpt2.context_length", kTinyGpt2CtxTrain);
    gguf_set_val_u32(gguf, "gpt2.embedding_length", kTinyEmbd);
    gguf_set_val_u32(gguf, "gpt2.block_count", 1);
    gguf_set_val_u32(gguf, "gpt2.feed_forward_length", kFf);
    gguf_set_val_u32(gguf, "gpt2.attention.head_count", kHeads);
    gguf_set_val_f32(gguf, "gpt2.attention.layer_norm_epsilon", 1e-5f);
    set_spm_vocab(gguf);

    ggml_init_params ip{};
    ip.mem_size = 4 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    Rng rng{0xA54FF53Au};
    // offset + uniform [-scale, scale]; scale 0 with offset 1 is a norm weight.
    auto tensor = [&](const char * name, int64_t ne0, int64_t ne1, float scale, float offset) {
        ggml_tensor * t =
            ne1 > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        auto * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = offset + (scale != 0.0f ? rng.next(scale) : 0.0f);
        gguf_add_tensor(gguf, t);
    };
    tensor("token_embd.weight", kTinyEmbd, kTinyVocab, 0.5f, 0.0f);
    tensor("position_embd.weight", kTinyEmbd, kTinyGpt2CtxTrain, 0.25f, 0.0f);
    tensor("output_norm.weight", kTinyEmbd, 0, 0.0f, 1.0f);
    tensor("output_norm.bias", kTinyEmbd, 0, 0.1f, 0.0f);
    tensor("output.weight", kTinyEmbd, kTinyVocab, 0.5f, 0.0f);
    tensor("blk.0.attn_norm.weight", kTinyEmbd, 0, 0.0f, 1.0f);
    tensor("blk.0.attn_norm.bias", kTinyEmbd, 0, 0.1f, 0.0f);
    tensor("blk.0.attn_qkv.weight", kTinyEmbd, 3 * kTinyEmbd, 0.5f, 0.0f);
    tensor("blk.0.attn_qkv.bias", 3 * kTinyEmbd, 0, 0.1f, 0.0f);
    tensor("blk.0.attn_output.weight", kTinyEmbd, kTinyEmbd, 0.5f, 0.0f);
    tensor("blk.0.attn_output.bias", kTinyEmbd, 0, 0.1f, 0.0f);
    tensor("blk.0.ffn_norm.weight", kTinyEmbd, 0, 0.0f, 1.0f);
    tensor("blk.0.ffn_norm.bias", kTinyEmbd, 0, 0.1f, 0.0f);
    tensor("blk.0.ffn_down.weight", kFf, kTinyEmbd, 0.5f, 0.0f);
    tensor("blk.0.ffn_down.bias", kTinyEmbd, 0, 0.1f, 0.0f);
    tensor("blk.0.ffn_up.weight", kTinyEmbd, kFf, 0.5f, 0.0f);
    tensor("blk.0.ffn_up.bias", kFf, 0, 0.1f, 0.0f);

    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gguf);
    if (!ok) throw std::runtime_error("could not write " + path);
    return path;
}

/// The tiny rerankers (see tiny_bert_reranker_path() and tiny_qwen3_reranker_path()); ported KV for KV and tensor for
/// tensor by TinyRerankerModel.bytes().
std::string write_tiny_reranker_model(bool qwen3) {
    const std::string path =
        temp_path(qwen3 ? "kggml-llama-tiny-qwen3-reranker-" : "kggml-llama-tiny-bert-reranker-", ".gguf");
    const std::string arch = qwen3 ? "qwen3" : "bert";
    const auto key = [&](const char * name) { return arch + "." + name; };

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", arch.c_str());
    gguf_set_val_str(gguf, "general.name", qwen3 ? "kggml-tiny-qwen3-reranker" : "kggml-tiny-bert-reranker");
    gguf_set_val_u32(gguf, "general.file_type", 0); // ALL_F32
    gguf_set_val_u32(gguf, key("context_length").c_str(), kTinyRerankCtxTrain);
    gguf_set_val_u32(gguf, key("embedding_length").c_str(), kTinyEmbd);
    gguf_set_val_u32(gguf, key("block_count").c_str(), 1);
    gguf_set_val_u32(gguf, key("feed_forward_length").c_str(), kFf);
    gguf_set_val_u32(gguf, key("attention.head_count").c_str(), kHeads);
    gguf_set_val_u32(gguf, key("attention.head_count_kv").c_str(), kHeads);
    if (qwen3) {
        gguf_set_val_f32(gguf, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_u32(gguf, "qwen3.rope.dimension_count", kTinyEmbd / kHeads);
        gguf_set_val_f32(gguf, "qwen3.rope.freq_base", 10000.0f);
        gguf_set_val_u32(gguf, "qwen3.vocab_size", kTinyVocab);
        gguf_set_val_u32(gguf, "qwen3.pooling_type", 4); // LLAMA_POOLING_TYPE_RANK
        const char * labels[] = {"yes", "no"};
        gguf_set_arr_str(gguf, "qwen3.classifier.output_labels", labels, 2);
        set_spm_vocab(gguf);
        gguf_set_val_str(gguf, "tokenizer.chat_template.rerank", kTinyRerankTemplate);
    } else {
        // As converted BERT rerankers: no pooling_type and no labels, only the head's tensors tell.
        gguf_set_val_f32(gguf, "bert.attention.layer_norm_epsilon", 1e-5f);
        gguf_set_val_bool(gguf, "bert.attention.causal", false);
        gguf_set_val_u32(gguf, "bert.vocab_size", kTinyVocab);
        gguf_set_val_u32(gguf, "tokenizer.ggml.token_type_count", 1);
        set_spm_vocab(gguf, false, true);
    }

    ggml_init_params ip{};
    ip.mem_size = 4 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    Rng rng{0x3C6EF372u};
    // offset + uniform [-scale, scale]; scale 0 with offset 1 is a norm weight.
    auto tensor = [&](const char * name, int64_t ne0, int64_t ne1, float scale, float offset) {
        ggml_tensor * t =
            ne1 > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        auto * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = offset + (scale != 0.0f ? rng.next(scale) : 0.0f);
        gguf_add_tensor(gguf, t);
    };
    tensor("token_embd.weight", kTinyEmbd, kTinyVocab, 0.5f, 0.0f);
    if (qwen3) {
        tensor("output_norm.weight", kTinyEmbd, 0, 0.0f, 1.0f);
        tensor("cls.output.weight", kTinyEmbd, 2, 0.5f, 0.0f);
        tensor("blk.0.attn_norm.weight", kTinyEmbd, 0, 0.0f, 1.0f);
        tensor("blk.0.attn_q_norm.weight", kTinyEmbd / kHeads, 0, 0.0f, 1.0f);
        tensor("blk.0.attn_k_norm.weight", kTinyEmbd / kHeads, 0, 0.0f, 1.0f);
        tensor("blk.0.ffn_norm.weight", kTinyEmbd, 0, 0.0f, 1.0f);
        tensor("blk.0.ffn_gate.weight", kTinyEmbd, kFf, 0.5f, 0.0f);
    } else {
        tensor("position_embd.weight", kTinyEmbd, kTinyRerankCtxTrain, 0.25f, 0.0f);
        tensor("token_embd_norm.weight", kTinyEmbd, 0, 0.0f, 1.0f);
        tensor("token_embd_norm.bias", kTinyEmbd, 0, 0.1f, 0.0f);
        tensor("cls.weight", kTinyEmbd, kTinyEmbd, 0.5f, 0.0f);
        tensor("cls.bias", kTinyEmbd, 0, 0.1f, 0.0f);
        tensor("cls.output.weight", kTinyEmbd, 1, 0.5f, 0.0f);
        tensor("cls.output.bias", 1, 0, 0.1f, 0.0f);
        tensor("blk.0.attn_output_norm.weight", kTinyEmbd, 0, 0.0f, 1.0f);
        tensor("blk.0.attn_output_norm.bias", kTinyEmbd, 0, 0.1f, 0.0f);
        tensor("blk.0.layer_output_norm.weight", kTinyEmbd, 0, 0.0f, 1.0f);
        tensor("blk.0.layer_output_norm.bias", kTinyEmbd, 0, 0.1f, 0.0f);
    }
    tensor("blk.0.attn_q.weight", kTinyEmbd, kTinyEmbd, 0.5f, 0.0f);
    tensor("blk.0.attn_k.weight", kTinyEmbd, kTinyEmbd, 0.5f, 0.0f);
    tensor("blk.0.attn_v.weight", kTinyEmbd, kTinyEmbd, 0.5f, 0.0f);
    tensor("blk.0.attn_output.weight", kTinyEmbd, kTinyEmbd, 0.5f, 0.0f);
    tensor("blk.0.ffn_down.weight", kFf, kTinyEmbd, 0.5f, 0.0f);
    tensor("blk.0.ffn_up.weight", kTinyEmbd, kFf, 0.5f, 0.0f);

    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gguf);
    if (!ok) throw std::runtime_error("could not write " + path);
    return path;
}

/// tiny_jina_reranker_path() with its `head`, tiny_jina_embedder_path() without.
std::string write_tiny_jina_model(bool head) {
    const std::string path = temp_path(head ? "kggml-llama-tiny-jina-reranker-" : "kggml-llama-tiny-jina-", ".gguf");
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "jina-bert-v2");
    gguf_set_val_str(gguf, "general.name", "kggml-tiny-jina");
    gguf_set_val_u32(gguf, "general.file_type", 0); // ALL_F32
    gguf_set_val_u32(gguf, "jina-bert-v2.context_length", kTinyRerankCtxTrain);
    gguf_set_val_u32(gguf, "jina-bert-v2.embedding_length", kTinyEmbd);
    gguf_set_val_u32(gguf, "jina-bert-v2.block_count", 1);
    gguf_set_val_u32(gguf, "jina-bert-v2.feed_forward_length", kFf);
    gguf_set_val_u32(gguf, "jina-bert-v2.attention.head_count", kHeads);
    gguf_set_val_f32(gguf, "jina-bert-v2.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_bool(gguf, "jina-bert-v2.attention.causal", false);
    gguf_set_val_u32(gguf, "tokenizer.ggml.token_type_count", 1);
    set_spm_vocab(gguf, false, true);

    ggml_init_params ip{};
    ip.mem_size = 4 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    Rng rng{0x510E527Fu};
    // offset + uniform [-scale, scale]
    auto tensor = [&](const char * name, int64_t ne0, int64_t ne1, float scale, float offset) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        auto * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = offset + rng.next(scale);
        gguf_add_tensor(gguf, t);
    };
    tensor("token_embd.weight", kTinyEmbd, kTinyVocab, 0.5f, 0.0f);
    tensor("token_types.weight", kTinyEmbd, 1, 0.1f, 0.0f);
    tensor("token_embd_norm.weight", kTinyEmbd, 1, 0.1f, 1.0f);
    tensor("token_embd_norm.bias", kTinyEmbd, 1, 0.1f, 0.0f);
    if (head) {
        tensor("cls.weight", kTinyEmbd, 1, 0.2f, 0.0f);
        tensor("cls.bias", 1, 1, 0.1f, 0.0f);
    }
    for (const char * name : {"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"}) {
        tensor(name, kTinyEmbd, kTinyEmbd, 0.5f, 0.0f);
    }
    tensor("blk.0.attn_output.weight", kTinyEmbd, kTinyEmbd, 0.5f, 0.0f);
    tensor("blk.0.attn_output.bias", kTinyEmbd, 1, 0.1f, 0.0f);
    tensor("blk.0.attn_output_norm.weight", kTinyEmbd, 1, 0.1f, 1.0f);
    tensor("blk.0.attn_output_norm.bias", kTinyEmbd, 1, 0.1f, 0.0f);
    tensor("blk.0.ffn_up.weight", kTinyEmbd, kFf, 0.5f, 0.0f);
    tensor("blk.0.ffn_down.weight", kFf, kTinyEmbd, 0.5f, 0.0f);
    tensor("blk.0.ffn_down.bias", kTinyEmbd, 1, 0.1f, 0.0f);
    tensor("blk.0.layer_output_norm.weight", kTinyEmbd, 1, 0.1f, 1.0f);
    tensor("blk.0.layer_output_norm.bias", kTinyEmbd, 1, 0.1f, 0.0f);

    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gguf);
    if (!ok) throw std::runtime_error("could not write " + path);
    return path;
}

/// The tiny T5 model (see tiny_t5_model_path()).
std::string write_tiny_t5_model() {
    const std::string path = temp_path("kggml-llama-tiny-t5-", ".gguf");

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "t5");
    gguf_set_val_str(gguf, "general.name", "kggml-tiny-t5");
    gguf_set_val_u32(gguf, "t5.context_length", kTinyCtxTrain);
    gguf_set_val_u32(gguf, "t5.embedding_length", kTinyEmbd);
    gguf_set_val_u32(gguf, "t5.block_count", 1);
    gguf_set_val_u32(gguf, "t5.feed_forward_length", kFf);
    gguf_set_val_u32(gguf, "t5.attention.head_count", kHeads);
    gguf_set_val_f32(gguf, "t5.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_f32(gguf, "t5.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_u32(gguf, "t5.attention.relative_buckets_count", 32);
    gguf_set_val_u32(gguf, "t5.decoder_start_token_id", 0);
    set_spm_vocab(gguf);

    ggml_init_params ip{};
    ip.mem_size = 4 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    Rng rng{0x1234567u};
    // ne1 == 0: a norm weight of ones.
    auto tensor = [&](const std::string & name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t =
            ne1 > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        auto * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = ne1 > 0 ? rng.next(0.3f) : 1.0f;
        gguf_add_tensor(gguf, t);
    };
    tensor("token_embd.weight", kTinyEmbd, kTinyVocab);
    tensor("enc.output_norm.weight", kTinyEmbd, 0);
    tensor("dec.output_norm.weight", kTinyEmbd, 0);
    for (const std::string block : {"enc.blk.0.", "dec.blk.0."}) {
        const bool decoder = block[0] == 'd';
        tensor(block + "attn_norm.weight", kTinyEmbd, 0);
        tensor(block + "attn_rel_b.weight", kHeads, 32);
        if (decoder) tensor(block + "cross_attn_norm.weight", kTinyEmbd, 0);
        for (const char * part : {"q", "k", "v", "o"}) {
            tensor(block + "attn_" + part + ".weight", kTinyEmbd, kTinyEmbd);
            if (decoder) tensor(block + "cross_attn_" + part + ".weight", kTinyEmbd, kTinyEmbd);
        }
        tensor(block + "ffn_norm.weight", kTinyEmbd, 0);
        tensor(block + "ffn_down.weight", kFf, kTinyEmbd);
        tensor(block + "ffn_up.weight", kTinyEmbd, kFf);
    }

    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gguf);
    if (!ok) throw std::runtime_error("could not write " + path);
    return path;
}

/// The tiny audio projector's hparam KVs (tiny_model.hpp), in this order.
void set_tiny_audio_kvs(gguf_context * gguf) {
    gguf_set_val_u32(gguf, "clip.audio.embedding_length", kTinyAudioEmbd);
    gguf_set_val_u32(gguf, "clip.audio.feed_forward_length", kTinyAudioFf);
    gguf_set_val_u32(gguf, "clip.audio.block_count", 1);
    gguf_set_val_u32(gguf, "clip.audio.projection_dim", kTinyEmbd);
    gguf_set_val_u32(gguf, "clip.audio.attention.head_count", kTinyAudioHeads);
    gguf_set_val_f32(gguf, "clip.audio.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32(gguf, "clip.audio.num_mel_bins", kTinyAudioMelBins);
}

/// The tiny audio projector's tensors (tiny_model.hpp), in this order, in `ctx` (which must hold ~60 KB).
void add_tiny_audio_tensors(gguf_context * gguf, ggml_context * ctx) {
    Rng rng{kTinyAudioSeed};
    // ne0 first; trailing 1s are not written (gguf stores ggml_n_dims dimensions). `one` = filled with 1.0f, no draw.
    auto tensor = [&](const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2, bool one) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        auto * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = one ? 1.0f : rng.next(kTinyAudioScale);
        gguf_add_tensor(gguf, t);
    };
    constexpr int64_t e = kTinyAudioEmbd;
    // Whisper encoder (tools/mtmd/models/whisper-enc.cpp): conv1d kernels [K, C_in, C_out], biases [1, C_out].
    tensor("a.conv1d.1.weight", 3, kTinyAudioMelBins, e, false);
    tensor("a.conv1d.1.bias", 1, e, 1, false);
    tensor("a.conv1d.2.weight", 3, e, e, false);
    tensor("a.conv1d.2.bias", 1, e, 1, false);
    tensor("a.position_embd.weight", e, kTinyAudioPositions, 1, false);
    tensor("a.blk.0.ln1.weight", e, 1, 1, true);
    tensor("a.blk.0.ln1.bias", e, 1, 1, false);
    tensor("a.blk.0.attn_q.weight", e, e, 1, false);
    tensor("a.blk.0.attn_q.bias", e, 1, 1, false);
    tensor("a.blk.0.attn_k.weight", e, e, 1, false); // Whisper: no K bias
    tensor("a.blk.0.attn_v.weight", e, e, 1, false);
    tensor("a.blk.0.attn_v.bias", e, 1, 1, false);
    tensor("a.blk.0.attn_out.weight", e, e, 1, false);
    tensor("a.blk.0.attn_out.bias", e, 1, 1, false);
    tensor("a.blk.0.ln2.weight", e, 1, 1, true);
    tensor("a.blk.0.ln2.bias", e, 1, 1, false);
    tensor("a.blk.0.ffn_up.weight", e, kTinyAudioFf, 1, false);
    tensor("a.blk.0.ffn_up.bias", kTinyAudioFf, 1, 1, false);
    tensor("a.blk.0.ffn_down.weight", kTinyAudioFf, e, 1, false);
    tensor("a.blk.0.ffn_down.bias", e, 1, 1, false);
    // Qwen2-Audio projector (PROJECTOR_TYPE_QWEN2A): one linear layer to the text model's width.
    tensor("mm.a.fc.weight", e, kTinyEmbd, 1, false);
    tensor("mm.a.fc.bias", kTinyEmbd, 1, 1, false);
}

/// The tiny audio projector (see tiny_audio_mmproj_path()).
std::string write_tiny_audio_mmproj_file() {
    const std::string path = temp_path("kggml-llama-tiny-audio-mmproj-", ".gguf");
    write_tiny_audio_mmproj(path);
    return path;
}

enum class TinyVision { kMlp, kOmni, kGemma3, kQwen3vl };

/// The tiny vision projector; kOmni (tiny_omni_mmproj_path()) adds the tiny audio encoder, kGemma3
/// (tiny_gemma3_mmproj_path()) and kQwen3vl (tiny_qwen3vl_mmproj_path()) replace the MLP projector with their own.

std::string write_tiny_mmproj(TinyVision variant = TinyVision::kMlp) {
    const bool omni = variant == TinyVision::kOmni;
    const bool gemma3 = variant == TinyVision::kGemma3;
    const bool qwen3vl = variant == TinyVision::kQwen3vl;
    const std::string path = temp_path(omni      ? "kggml-llama-tiny-omni-mmproj-"
                                       : gemma3  ? "kggml-llama-tiny-gemma3-mmproj-"
                                       : qwen3vl ? "kggml-llama-tiny-qwen3vl-mmproj-"
                                                 : "kggml-llama-tiny-mmproj-",
                                       ".gguf");
    constexpr int32_t kVEmbd = 16;
    constexpr int32_t kVFf = 32;
    constexpr int32_t kVLayers = 2;
    constexpr int32_t kVHeads = 2;
    constexpr int32_t kPatch = 14;
    constexpr int32_t kPatches = (kTinyMmprojImageSize / kPatch) * (kTinyMmprojImageSize / kPatch);
    static_assert(kPatches == kTinyMmprojImageTokens, "one embedding per patch");

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "clip");
    gguf_set_val_str(gguf, "general.name", "kggml-tiny-mmproj");
    gguf_set_val_u32(gguf, "general.file_type", 0); // ALL_F32
    gguf_set_val_bool(gguf, "clip.has_vision_encoder", true);
    // Mixed modalities name their projector per modality: one clip.projector_type would apply to both.
    gguf_set_val_str(gguf, omni ? "clip.vision.projector_type" : "clip.projector_type",
                     gemma3    ? "gemma3"
                     : qwen3vl ? "qwen3vl_merger"
                               : "mlp");
    if (gemma3) gguf_set_val_u32(gguf, "clip.vision.projector.scale_factor", 1); // no pooling: one token per patch
    gguf_set_val_u32(gguf, "clip.vision.image_size", kTinyMmprojImageSize);
    gguf_set_val_u32(gguf, "clip.vision.patch_size", kPatch);
    gguf_set_val_u32(gguf, "clip.vision.embedding_length", kVEmbd);
    gguf_set_val_u32(gguf, "clip.vision.feed_forward_length", kVFf);
    gguf_set_val_u32(gguf, "clip.vision.block_count", kVLayers);
    gguf_set_val_u32(gguf, "clip.vision.projection_dim", kTinyEmbd);
    gguf_set_val_u32(gguf, "clip.vision.attention.head_count", kVHeads);
    gguf_set_val_f32(gguf, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    const float mean_std[3] = {0.5f, 0.5f, 0.5f};
    gguf_set_arr_data(gguf, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean_std, 3);
    gguf_set_arr_data(gguf, "clip.vision.image_std", GGUF_TYPE_FLOAT32, mean_std, 3);

    ggml_init_params ip{};
    ip.mem_size = 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    Rng rng{0x2545F491u};
    auto tensor = [&](const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, float fill) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
        ggml_set_name(t, name.c_str());
        auto * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = fill != 0.0f ? fill : rng.next(0.25f);
        gguf_add_tensor(gguf, t);
    };
    // conv2d kernel [KW, KH, C_in, C_out]
    tensor("v.patch_embd.weight", kPatch, kPatch, 3, kVEmbd, 0.0f);
    if (qwen3vl) {
        tensor("v.patch_embd.weight.1", kPatch, kPatch, 3, kVEmbd, 0.0f); // the second frame of a pair
        tensor("v.patch_embd.bias", kVEmbd, 1, 1, 1, 0.0f);
    }
    tensor("v.position_embd.weight", kVEmbd, kPatches, 1, 1, 0.0f);
    for (int il = 0; il < kVLayers; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        tensor(b + "ln1.weight", kVEmbd, 1, 1, 1, 1.0f);
        tensor(b + "ln1.bias", kVEmbd, 1, 1, 1, 0.0f);
        if (qwen3vl) {
            tensor(b + "attn_qkv.weight", kVEmbd, 3 * kVEmbd, 1, 1, 0.0f);
            tensor(b + "attn_qkv.bias", 3 * kVEmbd, 1, 1, 1, 0.0f);
            tensor(b + "attn_out.weight", kVEmbd, kVEmbd, 1, 1, 0.0f);
            tensor(b + "attn_out.bias", kVEmbd, 1, 1, 1, 0.0f);
        } else {
            for (const char * m : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
                tensor(b + m + ".weight", kVEmbd, kVEmbd, 1, 1, 0.0f);
                tensor(b + m + ".bias", kVEmbd, 1, 1, 1, 0.0f);
            }
        }
        tensor(b + "ln2.weight", kVEmbd, 1, 1, 1, 1.0f);
        tensor(b + "ln2.bias", kVEmbd, 1, 1, 1, 0.0f);
        tensor(b + "ffn_up.weight", kVEmbd, kVFf, 1, 1, 0.0f);
        tensor(b + "ffn_up.bias", kVFf, 1, 1, 1, 0.0f);
        tensor(b + "ffn_down.weight", kVFf, kVEmbd, 1, 1, 0.0f);
        tensor(b + "ffn_down.bias", kVEmbd, 1, 1, 1, 0.0f);
    }
    if (gemma3) {
        tensor("mm.input_projection.weight", kTinyEmbd, kVEmbd, 1, 1, 0.0f);
        tensor("mm.soft_emb_norm.weight", kVEmbd, 1, 1, 1, 1.0f);
    } else {
        tensor("mm.0.weight", qwen3vl ? 4 * kVEmbd : kVEmbd, kTinyEmbd, 1, 1, 0.0f); // Qwen merges 2x2 patches
        tensor("mm.0.bias", kTinyEmbd, 1, 1, 1, 0.0f);
        tensor("mm.2.weight", kTinyEmbd, kTinyEmbd, 1, 1, 0.0f);
        tensor("mm.2.bias", kTinyEmbd, 1, 1, 1, 0.0f);
    }
    ggml_context * audio_ctx = nullptr;
    if (omni) {
        gguf_set_val_bool(gguf, "clip.has_audio_encoder", true);
        gguf_set_val_str(gguf, "clip.audio.projector_type", "qwen2a");
        set_tiny_audio_kvs(gguf);
        ggml_init_params aip{};
        aip.mem_size = 256 * 1024;
        aip.mem_buffer = nullptr;
        aip.no_alloc = false;
        audio_ctx = ggml_init(aip);
        add_tiny_audio_tensors(gguf, audio_ctx);
    }

    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    if (audio_ctx != nullptr) ggml_free(audio_ctx);
    ggml_free(ctx);
    gguf_free(gguf);
    if (!ok) throw std::runtime_error("could not write " + path);
    return path;
}

} // namespace

void write_tiny_audio_mmproj(const std::string & path) {
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "clip");
    gguf_set_val_str(gguf, "general.name", "kggml-tiny-audio-mmproj");
    gguf_set_val_u32(gguf, "general.file_type", 0); // ALL_F32
    gguf_set_val_bool(gguf, "clip.has_audio_encoder", true);
    gguf_set_val_str(gguf, "clip.projector_type", "qwen2a");
    set_tiny_audio_kvs(gguf);

    ggml_init_params ip{};
    ip.mem_size = 256 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    add_tiny_audio_tensors(gguf, ctx);

    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gguf);
    if (!ok) throw std::runtime_error("could not write " + path);
}

void write_tiny_lora(const std::string & path, TinyLora variant) {
    if (variant == TinyLora::TRUNCATED) {
        const std::string & valid = tiny_lora_path(TinyLora::VALID);
        std::ifstream in(valid, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2));
        if (!out) throw std::runtime_error("could not write " + path);
        return;
    }
    constexpr int32_t kRank = 4;
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", variant == TinyLora::WRONG_ARCH ? "gpt2" : "llama");
    gguf_set_val_str(gguf, "general.type", variant == TinyLora::NOT_ADAPTER ? "model" : "adapter");
    gguf_set_val_str(gguf, "adapter.type", "lora");
    gguf_set_val_f32(gguf, "adapter.lora.alpha", 8.0f);
    if (variant == TinyLora::ALORA) {
        const uint32_t invocation[2] = {static_cast<uint32_t>(kTinyLetterBase),
                                        static_cast<uint32_t>(kTinyLetterBase + 1)};
        gguf_set_arr_data(gguf, "adapter.alora.invocation_tokens", GGUF_TYPE_UINT32, invocation, 2);
    }

    ggml_init_params ip{};
    ip.mem_size = 256 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    Rng rng{0x1F83D9ABu};
    auto tensor = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        auto * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = rng.next(0.5f);
        gguf_add_tensor(gguf, t);
    };
    // A is [n_in, rank], B is [rank, n_out] (ggml ne0 first): delta W x = B (A x), as convert_lora_to_gguf.py writes.
    tensor("blk.0.attn_q.weight.lora_a", variant == TinyLora::WRONG_SHAPE ? kTinyEmbd / 2 : kTinyEmbd, kRank);
    tensor("blk.0.attn_q.weight.lora_b", kRank, kTinyEmbd);
    tensor("blk.0.attn_v.weight.lora_a", kTinyEmbd, kRank);
    tensor("blk.0.attn_v.weight.lora_b", kRank, kTinyEmbd);

    const bool ok = gguf_write_to_file(gguf, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gguf);
    if (!ok) throw std::runtime_error("could not write " + path);
}

const std::string & tiny_lora_path(TinyLora variant) {
    static const std::string paths[] = {
        temp_path("kggml-llama-tiny-lora-valid-", ".gguf"), temp_path("kggml-llama-tiny-lora-shape-", ".gguf"),
        temp_path("kggml-llama-tiny-lora-arch-", ".gguf"),  temp_path("kggml-llama-tiny-lora-model-", ".gguf"),
        temp_path("kggml-llama-tiny-lora-alora-", ".gguf"), temp_path("kggml-llama-tiny-lora-truncated-", ".gguf"),
    };
    static bool written[std::size(paths)] = {};
    const auto index = static_cast<size_t>(variant);
    if (!written[index]) {
        write_tiny_lora(paths[index], variant);
        written[index] = true;
    }
    return paths[index];
}

const std::string & tiny_mmproj_path() {
    static const std::string path = write_tiny_mmproj();
    return path;
}

const std::string & tiny_gemma3_mmproj_path() {
    static const std::string path = write_tiny_mmproj(TinyVision::kGemma3);
    return path;
}

const std::string & tiny_qwen3vl_mmproj_path() {
    static const std::string path = write_tiny_mmproj(TinyVision::kQwen3vl);
    return path;
}

const std::string & tiny_audio_mmproj_path() {
    static const std::string path = write_tiny_audio_mmproj_file();
    return path;
}

const std::string & tiny_omni_mmproj_path() {
    static const std::string path = write_tiny_mmproj(TinyVision::kOmni);
    return path;
}

const std::string & tiny_model_path() {
    static const std::string path = write_tiny_model(nullptr);
    return path;
}

const std::string & tiny_head32_model_path() {
    static const std::string path = write_tiny_model(nullptr, 1);
    return path;
}
const std::string & tiny_variant_model_path(TinyVariant variant) {
    static const std::string paths[] = {
        tiny_model_path(),
        write_tiny_model(nullptr, kHeads, TinyVariant::ALT_WEIGHTS),
        write_tiny_model(nullptr, kHeads, TinyVariant::INCOMPATIBLE_VOCAB),
        write_tiny_model(nullptr, kHeads, TinyVariant::NON_CAUSAL),
    };
    return paths[static_cast<int>(variant)];
}

const std::string & tiny_qwen2_model_path() {
    static const std::string path = write_tiny_qwen2_model();
    return path;
}

const std::string & tiny_mamba_model_path() {
    static const std::string path = write_tiny_mamba_model();
    return path;
}

const std::string & tiny_gpt2_model_path() {
    static const std::string path = write_tiny_gpt2_model();
    return path;
}

const std::string & tiny_bert_reranker_path() {
    static const std::string path = write_tiny_reranker_model(false);
    return path;
}

const std::string & tiny_qwen3_reranker_path() {
    static const std::string path = write_tiny_reranker_model(true);
    return path;
}

const std::string & tiny_jina_reranker_path() {
    static const std::string path = write_tiny_jina_model(true);
    return path;
}

const std::string & tiny_jina_embedder_path() {
    static const std::string path = write_tiny_jina_model(false);
    return path;
}

const std::string & tiny_chat_model_path() {
    static const std::string path = write_tiny_model(kTinyChatTemplate);
    return path;
}

std::string write_tiny_chat_model(const std::string & chat_template) {
    return write_tiny_model(chat_template.c_str());
}

const std::string & tiny_t5_model_path() {
    static const std::string path = write_tiny_t5_model();
    return path;
}

const std::string & truncated_model_path() {
    static const std::string path = [] {
        std::ifstream in(tiny_model_path(), std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string p = temp_path("kggml-llama-truncated-", ".gguf");
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2));
        return p;
    }();
    return path;
}

const std::string & garbage_model_path() {
    static const std::string path = [] {
        const std::string p = temp_path("kggml-llama-garbage-", ".gguf");
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out << "this is not a GGUF model, just some bytes with a bad magic number";
        return p;
    }();
    return path;
}

} // namespace kggml::test
