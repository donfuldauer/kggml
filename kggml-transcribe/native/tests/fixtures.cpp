// fixtures.cpp - see fixtures.hpp.
#include "fixtures.hpp"

#include "ggml.h"
#include "gguf.h"

#include <atomic>
#include <cstdio>
#include <fstream>
#include <stdexcept>

#if defined(_WIN32)
#    include <process.h>
#    define KGGML_GETPID _getpid
#else
#    include <unistd.h>
#    define KGGML_GETPID getpid
#endif

namespace kggml::test {

namespace {

constexpr int64_t kEncWidth = 8;
constexpr int64_t kEncHeads = 2;
constexpr int64_t kEncFfn = 16;
constexpr int64_t kDecWidth = 8;
constexpr int64_t kDecHeads = 2;
constexpr int64_t kDecFfn = 16;
constexpr int64_t kFrameLen = 80; // 5 ms at 16 kHz

/// xorshift32 in [-scale, scale].
struct Random {
    uint32_t state;
    float next(float scale) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return (static_cast<float>(state & 0xFFFFu) / 65535.0f * 2.0f - 1.0f) * scale;
    }
};

class Writer {
public:
    explicit Writer(std::string omit) : omit_(std::move(omit)) {
        ggml_init_params ip{};
        ip.mem_size = size_t{8} << 20;
        ip.mem_buffer = nullptr;
        ip.no_alloc = false;
        ctx_ = ggml_init(ip);
        if (ctx_ == nullptr) throw std::runtime_error("ggml_init failed");
        gguf_ = gguf_init_empty();
    }
    Writer(const Writer &) = delete;
    Writer & operator=(const Writer &) = delete;
    Writer(Writer &&) = delete;
    Writer & operator=(Writer &&) = delete;
    ~Writer() {
        gguf_free(gguf_);
        ggml_free(ctx_);
    }

    gguf_context * gguf() { return gguf_; }

    /// An F32 tensor of ggml shape `ne` filled with random values in [-scale, scale] (or `fill` when scale is 0).
    void tensor(const std::string & name, std::initializer_list<int64_t> ne, float scale, float fill = 1.0f) {
        if (name == omit_) return;
        const std::vector<int64_t> dims(ne);
        ggml_tensor * t = ggml_new_tensor(ctx_, GGML_TYPE_F32, static_cast<int>(dims.size()), dims.data());
        ggml_set_name(t, name.c_str());
        auto * data = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            data[i] = scale == 0.0f ? fill : random_.next(scale);
        }
        gguf_add_tensor(gguf_, t);
    }

    void write(const std::string & path) {
        if (!gguf_write_to_file(gguf_, path.c_str(), false)) throw std::runtime_error("gguf_write_to_file failed");
    }

private:
    std::string omit_;
    ggml_context * ctx_ = nullptr;
    gguf_context * gguf_ = nullptr;
    Random random_{0x2545F491u};
};

std::vector<std::string> vocabulary() {
    std::vector<std::string> tokens = {"<unk>", "<s>", "</s>"};
    for (int b = 0; b < 256; ++b) {
        char piece[8];
        std::snprintf(piece, sizeof piece, "<0x%02X>", b);
        tokens.emplace_back(piece);
    }
    const std::string space = "\xE2\x96\x81"; // U+2581, SentencePiece's word boundary
    for (const char * word : {"hello", "world", "kggml", "a"}) {
        tokens.push_back(space + word);
    }
    tokens.emplace_back("s");
    return tokens;
}

} // namespace

std::string temp_path(const char * stem, const char * ext) {
    static std::atomic<int> counter{0};
    return ::testing::TempDir() + stem + std::to_string(KGGML_GETPID()) + "-" + std::to_string(counter.fetch_add(1)) +
           ext;
}

std::string write_file(const char * stem, const char * ext, const std::string & bytes) {
    const std::string path = temp_path(stem, ext);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("cannot write " + path);
    return path;
}

namespace {

/// General keys: architecture, variant, languages, capabilities and the raw-audio front end.
void write_general(gguf_context * g, const TinyMoonshineOptions & options) {
    const auto u32 = [&](const std::string & key, uint32_t v) { gguf_set_val_u32(g, key.c_str(), v); };
    const auto str = [&](const std::string & key, const char * v) { gguf_set_val_str(g, key.c_str(), v); };
    str("general.architecture", options.architecture.c_str());
    str("general.name", "kggml-transcribe-test-model");
    str("stt.variant", options.variant.c_str());
    const char * languages[] = {"en"};
    gguf_set_arr_str(g, "general.languages", languages, 1);
    gguf_set_val_bool(g, "stt.capability.lang_detect", false);
    gguf_set_val_bool(g, "stt.capability.translate", false);
    gguf_set_val_bool(g, "stt.capability.timestamps", false);
    gguf_set_val_bool(g, "stt.capability.streaming", options.streaming);
    str("stt.frontend.type", "raw");
    u32("stt.frontend.sample_rate", 16000);
}

/// Byte-level BPE tokenizer over vocabulary() (3 control tokens, 256 byte tokens, a few words) with one merge.
void write_tokenizer(gguf_context * g, const std::vector<std::string> & tokens) {
    const auto u32 = [&](const std::string & key, uint32_t v) { gguf_set_val_u32(g, key.c_str(), v); };
    const auto str = [&](const std::string & key, const char * v) { gguf_set_val_str(g, key.c_str(), v); };
    std::vector<const char *> token_ptrs;
    std::vector<int32_t> token_types;
    for (size_t i = 0; i < tokens.size(); ++i) {
        token_ptrs.push_back(tokens[i].c_str());
        token_types.push_back(i < 3 ? 3 : (i < 259 ? 6 : 1)); // control, byte, normal
    }
    str("tokenizer.ggml.model", "bpe");
    str("tokenizer.ggml.pre", "default");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    const char * merges[] = {"\xE2\x96\x81"
                             " a"};
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merges, 1);
    u32("tokenizer.ggml.unknown_token_id", 0);
    u32("tokenizer.ggml.bos_token_id", 1);
    u32("tokenizer.ggml.eos_token_id", 2);
    u32("tokenizer.ggml.padding_token_id", 0);
}

/// moonshine_streaming hyperparameters: one 8-wide encoder and decoder layer, sliding windows {16, 4}.
void write_hparams(gguf_context * g, const TinyMoonshineOptions & options, size_t vocab_size) {
    const std::string p = "stt.moonshine_streaming.";
    const auto u32 = [&](const std::string & key, uint32_t v) { gguf_set_val_u32(g, key.c_str(), v); };
    const auto str = [&](const std::string & key, const char * v) { gguf_set_val_str(g, key.c_str(), v); };
    u32(p + "encoder.n_layers", 1);
    u32(p + "encoder.d_model", static_cast<uint32_t>(kEncWidth));
    u32(p + "encoder.n_heads", static_cast<uint32_t>(kEncHeads));
    u32(p + "encoder.n_kv_heads", static_cast<uint32_t>(kEncHeads));
    u32(p + "encoder.head_dim", static_cast<uint32_t>(kEncWidth / kEncHeads));
    u32(p + "encoder.ffn_dim", static_cast<uint32_t>(kEncFfn));
    str(p + "encoder.activation", "gelu");
    gguf_set_val_f32(g, (p + "encoder.frame_ms").c_str(), 5.0f);
    u32(p + "encoder.frame_len", static_cast<uint32_t>(kFrameLen));
    const int32_t windows[] = {16, 4};
    gguf_set_arr_data(g, (p + "encoder.sliding_windows").c_str(), GGUF_TYPE_INT32, windows, 2);
    u32(p + "decoder.n_layers", 1);
    u32(p + "decoder.d_model", static_cast<uint32_t>(kDecWidth));
    u32(p + "decoder.n_heads", static_cast<uint32_t>(kDecHeads));
    u32(p + "decoder.n_kv_heads", static_cast<uint32_t>(kDecHeads));
    u32(p + "decoder.head_dim", static_cast<uint32_t>(kDecWidth / kDecHeads));
    u32(p + "decoder.ffn_dim", static_cast<uint32_t>(kDecFfn));
    str(p + "decoder.activation", "silu");
    u32(p + "decoder.vocab_size", static_cast<uint32_t>(vocab_size));
    u32(p + "decoder.max_position_embeddings", options.max_position_embeddings);
    gguf_set_val_bool(g, (p + "decoder.tie_word_embeddings").c_str(), false);
    gguf_set_val_f32(g, (p + "partial_rotary_factor").c_str(), 0.8f);
    gguf_set_val_f32(g, (p + "rope_theta").c_str(), 10000.0f);
    gguf_set_val_bool(g, (p + "attention_bias").c_str(), false);
    u32(p + "encoder_hidden_size", static_cast<uint32_t>(kEncWidth));
    gguf_set_val_bool(g, (p + "adapter_has_proj").c_str(), false);
    u32(p + "decoder_start_token_id", 1);
    u32(p + "bos_token_id", 1);
    u32(p + "eos_token_id", 2);
    u32(p + "pad_token_id", 0);
}

/// Random weights for every tensor the family loads (Writer skips TinyMoonshineOptions::omit_tensor).
void write_tensors(Writer & w, const TinyMoonshineOptions & options, int64_t vocab) {
    const auto max_pos = static_cast<int64_t>(options.max_position_embeddings);
    w.tensor("enc.embedder.comp.log_k", {1}, 0.0f, 0.0f);
    w.tensor("enc.embedder.linear.weight", {kFrameLen, kEncWidth}, 0.2f);
    w.tensor("enc.embedder.conv1.weight", {5, kEncWidth, 2 * kEncWidth}, 0.2f);
    w.tensor("enc.embedder.conv1.bias", {2 * kEncWidth}, 0.05f);
    w.tensor("enc.embedder.conv2.weight", {5, 2 * kEncWidth, kEncWidth}, 0.2f);
    w.tensor("enc.embedder.conv2.bias", {kEncWidth}, 0.05f);
    w.tensor("enc.final_norm.weight", {kEncWidth}, 0.0f);
    w.tensor("enc.blocks.0.norm_attn.weight", {kEncWidth}, 0.0f);
    for (const char * proj : {"q", "k", "v"}) {
        w.tensor(std::string("enc.blocks.0.attn.") + proj + ".weight", {kEncWidth, kEncWidth}, 0.3f);
    }
    w.tensor("enc.blocks.0.attn.out.weight", {kEncWidth, kEncWidth}, 0.3f);
    w.tensor("enc.blocks.0.norm_ffn.weight", {kEncWidth}, 0.0f);
    w.tensor("enc.blocks.0.ffn.fc1.weight", {kEncWidth, kEncFfn}, 0.3f);
    w.tensor("enc.blocks.0.ffn.fc1.bias", {kEncFfn}, 0.05f);
    w.tensor("enc.blocks.0.ffn.fc2.weight", {kEncFfn, kEncWidth}, 0.3f);
    w.tensor("enc.blocks.0.ffn.fc2.bias", {kEncWidth}, 0.05f);
    w.tensor("adapter.pos_emb.weight", {kEncWidth, max_pos}, 0.1f);
    w.tensor("dec.token_embd.weight", {kDecWidth, vocab}, 0.5f);
    w.tensor("dec.final_norm.weight", {kDecWidth}, 0.0f);
    w.tensor("dec.lm_head.weight", {kDecWidth, vocab}, 0.5f);
    w.tensor("dec.blocks.0.norm_self.weight", {kDecWidth}, 0.0f);
    w.tensor("dec.blocks.0.norm_cross.weight", {kDecWidth}, 0.0f);
    w.tensor("dec.blocks.0.norm_ffn.weight", {kDecWidth}, 0.0f);
    for (const char * attn : {"self_attn", "cross_attn"}) {
        for (const char * proj : {"q", "k", "v", "out"}) {
            w.tensor(std::string("dec.blocks.0.") + attn + "." + proj + ".weight", {kDecWidth, kDecWidth}, 0.3f);
        }
    }
    w.tensor("dec.blocks.0.ffn.fc1.weight", {kDecWidth, 2 * kDecFfn}, 0.3f);
    w.tensor("dec.blocks.0.ffn.fc1.bias", {2 * kDecFfn}, 0.05f);
    w.tensor("dec.blocks.0.ffn.fc2.weight", {kDecFfn, kDecWidth}, 0.3f);
    w.tensor("dec.blocks.0.ffn.fc2.bias", {kDecWidth}, 0.05f);
}

} // namespace

std::string write_tiny_moonshine(const TinyMoonshineOptions & options) {
    Writer w(options.omit_tensor);
    gguf_context * g = w.gguf();
    const std::vector<std::string> tokens = vocabulary();
    write_general(g, options);
    write_tokenizer(g, tokens);
    write_hparams(g, options, tokens.size());
    write_tensors(w, options, static_cast<int64_t>(tokens.size()));

    const std::string path = temp_path("tiny-moonshine", ".gguf");
    w.write(path);
    return path;
}

std::vector<float> noise(double seconds, uint32_t seed) {
    Random r{seed * 0x9E3779B9u + 1u};
    std::vector<float> pcm(static_cast<size_t>(seconds * KGGML_TRANSCRIBE_SAMPLE_RATE));
    for (float & s : pcm) {
        s = r.next(0.5f);
    }
    return pcm;
}

ContextPtr load(const std::string & path) {
    kggml_transcribe_context_params params{};
    EXPECT_EQ(kggml_transcribe_context_default_params(&params), KGGML_STATUS_OK);
    params.n_threads = 1; // ggml's workers spin: one thread keeps parallel CTest runs from starving each other
    kggml_transcribe_context * ctx = nullptr;
    EXPECT_EQ(kggml_transcribe_init_from_file(path.c_str(), &params, &ctx), KGGML_STATUS_OK)
        << kggml_transcribe_last_error();
    return ContextPtr(ctx);
}

} // namespace kggml::test
