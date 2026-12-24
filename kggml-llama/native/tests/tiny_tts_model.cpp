// tiny_tts_model.cpp - see tiny_tts_model.hpp. The tensor names and the dimensions that cannot shrink are those of
// llama.cpp's tools/mtmd/models/{kokoro,pockettts-*}.cpp: Kokoro's 512-wide host-side LSTMs, 2 x 128 style values, 9
// harmonics and 22 STFT values, Pocket TTS's 32 latents and its 4 x 5 x 6 x 16 upsampling.
#include "tiny_tts_model.hpp"

#include "ggml.h"
#include "gguf.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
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

constexpr int32_t kEmbd = 16;  // width of both backbones
constexpr int32_t kFf = 32;
constexpr int32_t kHeads = 2;
constexpr int32_t kStyle = 128;
constexpr int32_t kHidden = 512;
constexpr int32_t kLatent = 32;

std::string temp_path(const std::string & stem) {
    return ::testing::TempDir() + "kggml-tts-" + stem + "-" + std::to_string(KGGML_GETPID()) + ".gguf";
}

struct GgufDeleter {
    void operator()(gguf_context * g) const noexcept { gguf_free(g); }
};
struct GgmlDeleter {
    void operator()(ggml_context * c) const noexcept { ggml_free(c); }
};

/// One GGUF file: KVs through gguf(), tensors in call order. Random values come from one xorshift stream per file.
class Writer {
public:
    Writer(uint32_t seed, size_t megabytes) : state_(seed) {
        ggml_init_params ip{};
        ip.mem_size = megabytes * 1024 * 1024;
        ip.mem_buffer = nullptr;
        ip.no_alloc = false;
        ctx_.reset(ggml_init(ip));
        if (!ctx_ || !gguf_) throw std::runtime_error("out of memory");
    }

    gguf_context * gguf() { return gguf_.get(); }

    void constant(const std::string & name, std::initializer_list<int64_t> ne, float value) {
        for (float & v : f32(name, ne)) v = value;
    }
    void random(const std::string & name, std::initializer_list<int64_t> ne, float scale = 0.25f) {
        for (float & v : f32(name, ne)) v = draw(scale);
    }
    /// F16, as convolution kernels must be.
    void random16(const std::string & name, std::initializer_list<int64_t> ne, float scale = 0.25f) {
        ggml_tensor * t = add(name, GGML_TYPE_F16, ne);
        auto * d = static_cast<ggml_fp16_t *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = ggml_fp32_to_fp16(draw(scale));
    }
    void zero16(const std::string & name, std::initializer_list<int64_t> ne) {
        ggml_tensor * t = add(name, GGML_TYPE_F16, ne);
        std::memset(t->data, 0, ggml_nbytes(t));
    }
    /// `<name>.weight` F16 and `<name>.bias` F32.
    void conv(const std::string & name, std::initializer_list<int64_t> ne, int64_t bias) {
        random16(name + ".weight", ne);
        random(name + ".bias", {bias});
    }

    void write(const std::string & path) {
        if (!gguf_write_to_file(gguf_.get(), path.c_str(), false)) throw std::runtime_error("could not write " + path);
    }

private:
    struct Span {
        float * first;
        float * last;
        float * begin() const { return first; }
        float * end() const { return last; }
    };

    ggml_tensor * add(const std::string & name, ggml_type type, std::initializer_list<int64_t> ne) {
        ggml_tensor * t = ggml_new_tensor(ctx_.get(), type, static_cast<int>(ne.size()), ne.begin());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(gguf_.get(), t);
        return t;
    }
    Span f32(const std::string & name, std::initializer_list<int64_t> ne) {
        ggml_tensor * t = add(name, GGML_TYPE_F32, ne);
        auto * d = static_cast<float *>(t->data);
        return {d, d + ggml_nelements(t)};
    }
    float draw(float scale) {
        state_ ^= state_ << 13;
        state_ ^= state_ >> 17;
        state_ ^= state_ << 5;
        return (static_cast<float>(state_ & 0xFFFFFF) / static_cast<float>(0xFFFFFF) * 2.0f - 1.0f) * scale;
    }

    uint32_t state_;
    std::unique_ptr<gguf_context, GgufDeleter> gguf_{gguf_init_empty()};
    std::unique_ptr<ggml_context, GgmlDeleter> ctx_;
};

struct Vocab {
    std::vector<std::string> tokens;
    std::vector<float> scores;
    std::vector<int32_t> types;
    void add(std::string token, float score, int32_t type) {
        tokens.push_back(std::move(token));
        scores.push_back(score);
        types.push_back(type);
    }
};

// llama_token_type
constexpr int32_t kNormal = 1;
constexpr int32_t kUnknown = 2;
constexpr int32_t kControl = 3;

void set_strings(gguf_context * g, const char * key, const std::vector<std::string> & values) {
    std::vector<const char *> ptrs;
    ptrs.reserve(values.size());
    for (const auto & v : values) ptrs.push_back(v.c_str());
    gguf_set_arr_str(g, key, ptrs.data(), ptrs.size());
}

void set_vocab(gguf_context * g, const char * model, const Vocab & v) {
    gguf_set_val_str(g, "tokenizer.ggml.model", model);
    gguf_set_val_str(g, "tokenizer.ggml.pre", "default");
    set_strings(g, "tokenizer.ggml.tokens", v.tokens);
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, v.scores.data(), v.scores.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, v.types.data(), v.types.size());
}

void set_backbone(gguf_context * g, const std::string & arch, uint32_t n_ctx) {
    gguf_set_val_str(g, "general.architecture", arch.c_str());
    gguf_set_val_str(g, "general.name", ("kggml-tiny-" + arch).c_str());
    gguf_set_val_u32(g, "general.file_type", 0);
    gguf_set_val_u32(g, (arch + ".block_count").c_str(), 1);
    gguf_set_val_u32(g, (arch + ".context_length").c_str(), n_ctx);
    gguf_set_val_u32(g, (arch + ".embedding_length").c_str(), kEmbd);
    gguf_set_val_u32(g, (arch + ".feed_forward_length").c_str(), kFf);
    gguf_set_val_u32(g, (arch + ".attention.head_count").c_str(), kHeads);
    gguf_set_val_f32(g, (arch + ".attention.layer_norm_epsilon").c_str(), 1e-5f);
}

/// The "<prefix>." KVs of a projector's encoder or generator.
void set_audio(gguf_context * g, const std::string & prefix, const char * type, uint32_t embd, uint32_t ff,
               uint32_t blocks, uint32_t heads) {
    gguf_set_val_str(g, (prefix + ".projector_type").c_str(), type);
    gguf_set_val_u32(g, (prefix + ".projection_dim").c_str(), kEmbd);
    gguf_set_val_u32(g, (prefix + ".embedding_length").c_str(), embd);
    gguf_set_val_u32(g, (prefix + ".feed_forward_length").c_str(), ff);
    gguf_set_val_u32(g, (prefix + ".block_count").c_str(), blocks);
    gguf_set_val_u32(g, (prefix + ".attention.head_count").c_str(), heads);
    gguf_set_val_f32(g, (prefix + ".attention.layer_norm_epsilon").c_str(), 1e-5f);
}

void write_kokoro_backbone(const std::string & path, const char * tts_template) {
    Writer w(0x4B6F6B6Fu, 1);
    gguf_context * g = w.gguf();
    set_backbone(g, "kokoro", kTinyKokoroContext);
    gguf_set_val_bool(g, "kokoro.attention.causal", false);
    gguf_set_val_u32(g, "kokoro.pooling_type", 0);
    Vocab v;
    v.add("<pad>", 0.0f, kControl);
    v.add(" ", 0.0f, kNormal);
    for (char c = 'a'; c <= 'z'; ++c) v.add(std::string(1, c), 0.0f, kNormal);
    v.add(".", 0.0f, kNormal);
    v.add(",", 0.0f, kNormal);
    set_vocab(g, "llama", v);
    for (const char * key : {"bos", "eos", "padding"}) {
        gguf_set_val_u32(g, (std::string("tokenizer.ggml.") + key + "_token_id").c_str(), 0);
    }
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(g, "tokenizer.ggml.add_eos_token", false);
    if (tts_template != nullptr) {
        gguf_set_val_str(g, "tokenizer.chat_template.tts", tts_template);
        set_strings(g, "tokenizer.chat_templates", {"tts"});
        set_strings(g, "tokenizer.tts_dicts", {"words"});
        set_strings(g, "tokenizer.tts_dict.words.keys", {"hi"});
        set_strings(g, "tokenizer.tts_dict.words.values", {"\"hello\""});
    }

    const auto n_vocab = static_cast<int64_t>(v.tokens.size());
    constexpr int64_t kTok = 8; // width of the token and position embeddings
    w.random("token_embd.weight", {kEmbd, n_vocab});
    w.random("position_embd.weight", {kTok, kTinyKokoroContext});
    w.constant("token_embd_norm.weight", {kTok}, 1.0f);
    w.constant("token_embd_norm.bias", {kTok}, 0.0f);
    w.random("token_embd_proj.weight", {kTok, kEmbd});
    w.random("token_embd_proj.bias", {kEmbd});
    for (const char * part : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
        w.random(std::string("blk.0.") + part + ".weight", {kEmbd, kEmbd});
        w.random(std::string("blk.0.") + part + ".bias", {kEmbd});
    }
    for (const char * norm : {"attn_output_norm", "layer_output_norm"}) {
        w.constant(std::string("blk.0.") + norm + ".weight", {kEmbd}, 1.0f);
        w.constant(std::string("blk.0.") + norm + ".bias", {kEmbd}, 0.0f);
    }
    w.random("blk.0.ffn_up.weight", {kEmbd, kFf});
    w.random("blk.0.ffn_up.bias", {kFf});
    w.random("blk.0.ffn_down.weight", {kFf, kEmbd});
    w.random("blk.0.ffn_down.bias", {kEmbd});
    w.write(path);
}

/// AdainResBlk1d of `in` channels to `out`; `pool` doubles the length.
void adain_resblk(Writer & w, const std::string & name, int64_t in, int64_t out, bool pool) {
    w.conv(name + ".norm1.fc", {kStyle, 2 * in}, 2 * in);
    if (pool) {
        w.random(name + ".pool.weight", {in, 3});
        w.random(name + ".pool.bias", {in});
    }
    w.conv(name + ".conv1", {3, in, out}, out);
    w.conv(name + ".norm2.fc", {kStyle, 2 * out}, 2 * out);
    w.conv(name + ".conv2", {3, out, out}, out);
    if (in != out) w.random16(name + ".conv1x1.weight", {1, in, out});
}

/// AdaINResBlock1 of the generator with `ch` channels.
void gen_resblock(Writer & w, const std::string & name, int64_t ch) {
    for (const char * half : {"1", "2"}) {
        for (const char * unit : {".0", ".1", ".2"}) {
            const std::string at = std::string(half) + unit;
            w.conv(name + ".adain" + at + ".fc", {kStyle, 2 * ch}, 2 * ch);
            w.constant(name + ".alpha" + at, {ch}, 1.0f);
            w.conv(name + ".convs" + at, {3, ch, ch}, ch);
        }
    }
}

void write_kokoro_mmproj(const std::string & path) {
    Writer w(0x6D6D7072u, 16);
    gguf_context * g = w.gguf();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_str(g, "general.name", "kggml-tiny-kokoro-mmproj");
    gguf_set_val_u32(g, "general.file_type", 1);
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    set_audio(g, "clip.gen.audio", "kokoro", kHidden, kHidden, 1, 1);
    gguf_set_val_str(g, "clip.gen.audio.default_voice", "af_tiny");

    constexpr int64_t kCh = 4;
    w.random("voice.af_tiny", {2 * kStyle, 2});
    w.random("voice.am_tiny", {2 * kStyle, 2});
    w.random("a.gen.bert_enc.weight", {kEmbd, kHidden});
    w.random("a.gen.bert_enc.bias", {kHidden});
    // The LSTMs run on the host at their full width; zero weights keep them out of the random stream.
    const auto lstm = [&](const std::string & name, int64_t in) {
        for (const char * dir : {"", "_reverse"}) {
            w.zero16(name + ".weight_ih_l0" + dir, {in, 2 * kHidden});
            w.zero16(name + ".weight_hh_l0" + dir, {kHidden / 2, 2 * kHidden});
            w.random(name + ".bias_l0" + dir, {2 * kHidden});
        }
    };
    lstm("a.gen.pred.lstm", kHidden + kStyle);
    // Every duration bin saturates, so each token lasts kTinyKokoroFramesPerToken frames whatever the text is.
    w.constant("a.gen.pred.duration_proj.linear_layer.weight", {kHidden, kTinyKokoroFramesPerToken}, 0.0f);
    w.constant("a.gen.pred.duration_proj.linear_layer.bias", {kTinyKokoroFramesPerToken}, 20.0f);
    lstm("a.gen.pred.shared", kHidden + kStyle);
    for (const char * curve : {"F0", "N"}) {
        const std::string p = std::string("a.gen.pred.") + curve;
        adain_resblk(w, p + ".0", kHidden, kCh, false);
        adain_resblk(w, p + ".1", kCh, kCh, true);
        adain_resblk(w, p + ".2", kCh, kCh, false);
        w.random16(p + "_proj.weight", {1, kCh, 1});
        w.constant(p + "_proj.bias", {1}, curve[0] == 'F' ? 200.0f : 1.0f); // a voiced 200 Hz
    }
    w.random16("a.gen.text.embedding.weight", {kHidden, 30}); // one row per token of the backbone
    lstm("a.gen.text.lstm", kHidden);

    const std::string d = "a.gen.dec.";
    w.conv(d + "F0_conv", {3, 1, 1}, 1);
    w.conv(d + "N_conv", {3, 1, 1}, 1);
    adain_resblk(w, d + "encode", kHidden + 2, kCh, false);
    w.conv(d + "asr_res.0", {1, kHidden, 2}, 2);
    adain_resblk(w, d + "decode.0", kCh + 2 + 2, kCh, true);
    w.random(d + "generator.m_source.l_linear.weight", {9, 1});
    w.random(d + "generator.m_source.l_linear.bias", {1});
    // One stage upsamples by 60, the whole way to the STFT rate.
    w.conv(d + "generator.noise_convs.0", {1, 22, kCh}, kCh);
    gen_resblock(w, d + "generator.noise_res.0", kCh);
    w.random(d + "generator.ups.0.weight", {120, kCh, kCh});
    w.random(d + "generator.ups.0.bias", {kCh});
    for (const char * block : {"0", "1", "2"}) gen_resblock(w, d + "generator.resblocks." + block, kCh);
    w.random16(d + "generator.conv_post.weight", {7, kCh, 22}, 0.05f);
    w.constant(d + "generator.conv_post.bias", {22}, -2.0f);
    w.write(path);
}

void write_pocket_backbone(const std::string & path) {
    Writer w(0x506F636Bu, 1);
    gguf_context * g = w.gguf();
    set_backbone(g, "pockettts", 4096);
    gguf_set_val_f32(g, "pockettts.rope.freq_base", 10000.0f);
    Vocab v;
    v.add("<unk>", 0.0f, kUnknown);
    v.add("<s>", 0.0f, kControl);
    v.add("</s>", 0.0f, kControl);
    v.add("\xE2\x96\x81", -1.0f, kNormal); // "▁" (U+2581)
    for (char c = '!'; c <= '~'; ++c) v.add(std::string(1, c), -2.0f, kNormal);
    v.add("<|bos_before_voice|>", -1000.0f, kControl);
    v.add("<|audio_bos|>", -1000.0f, kControl);
    set_vocab(g, "t5", v);
    gguf_set_val_bool(g, "tokenizer.ggml.add_space_prefix", true);
    gguf_set_val_bool(g, "tokenizer.ggml.remove_extra_whitespaces", false);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(g, "tokenizer.ggml.add_eos_token", false);

    w.random("token_embd.weight", {kEmbd, static_cast<int64_t>(v.tokens.size())});
    w.constant("output_norm.weight", {kEmbd}, 1.0f);
    w.constant("output_norm.bias", {kEmbd}, 0.0f);
    for (const char * part : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
        w.random(std::string("blk.0.") + part + ".weight", {kEmbd, kEmbd});
    }
    for (const char * norm : {"attn_norm", "ffn_norm"}) {
        w.constant(std::string("blk.0.") + norm + ".weight", {kEmbd}, 1.0f);
        w.constant(std::string("blk.0.") + norm + ".bias", {kEmbd}, 0.0f);
    }
    w.random("blk.0.ffn_up.weight", {kEmbd, kFf});
    w.random("blk.0.ffn_down.weight", {kFf, kEmbd});
    w.write(path);
}

/// One block of mimi's transformer, `kEmbd` wide.
void mimi_block(Writer & w, const std::string & prefix) {
    for (const char * part : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
        w.random(prefix + part + ".weight", {kEmbd, kEmbd});
    }
    for (const char * n : {"1", "2"}) {
        w.constant(prefix + "ln" + n + ".weight", {kEmbd}, 1.0f);
        w.constant(prefix + "ln" + n + ".bias", {kEmbd}, 0.0f);
        w.constant(prefix + "ls" + n + ".weight", {kEmbd}, 0.1f);
    }
    w.random(prefix + "ffn_up.weight", {kEmbd, kFf});
    w.random(prefix + "ffn_down.weight", {kFf, kEmbd});
}

void write_pocket_mmproj(const std::string & path, bool speaker_encoder, bool voices = true) {
    Writer w(0x54545321u, 1);
    gguf_context * g = w.gguf();
    gguf_set_val_str(g, "general.architecture", "clip");
    gguf_set_val_str(g, "general.name", "kggml-tiny-pocket-mmproj");
    gguf_set_val_u32(g, "general.file_type", 1);
    if (speaker_encoder) {
        gguf_set_val_bool(g, "clip.has_audio_encoder", true);
        set_audio(g, "clip.audio", "pockettts_spkenc", kEmbd, kFf, 1, kHeads);
        gguf_set_val_u32(g, "clip.audio.num_mel_bins", 1);
    }
    gguf_set_val_bool(g, "clip.has_gen_audio_encoder", true);
    set_audio(g, "clip.gen.audio", "pockettts_gen", kEmbd, kFf, 1, kHeads);
    gguf_set_val_str(g, "clip.gen.audio.model_variant", "english");

    constexpr int64_t kCh = 4;
    constexpr int64_t kFlow = 8;
    if (voices) {
        w.random("voice.alba", {kEmbd, 5});
        w.random("voice.bob", {kEmbd, 3});
    }
    w.constant("a.gen.emb_mean", {kLatent}, 0.0f);
    w.constant("a.gen.emb_std", {kLatent}, 1.0f);
    const auto linear = [&](const std::string & name, int64_t in, int64_t out) {
        w.random(name + ".weight", {in, out});
        w.random(name + ".bias", {out});
    };
    const std::string f = "a.gen.flow.";
    linear(f + "cond_embd", kEmbd, kFlow);
    linear(f + "input_proj", kLatent, kFlow);
    linear(f + "final.ada", kFlow, 2 * kFlow);
    linear(f + "final.proj", kFlow, kLatent);
    linear(f + "blk.0.ada", kFlow, 3 * kFlow);
    w.constant(f + "blk.0.norm.weight", {kFlow}, 1.0f);
    w.constant(f + "blk.0.norm.bias", {kFlow}, 0.0f);
    linear(f + "blk.0.up", kFlow, kFlow);
    linear(f + "blk.0.down", kFlow, kFlow);
    for (const char * i : {"0", "1"}) {
        const std::string t = f + "time." + i;
        w.random(t + ".freqs", {kFlow / 2}, 1.0f);
        linear(t + ".up", kFlow, kFlow);
        linear(t + ".down", kFlow, kFlow);
        w.constant(t + ".norm", {kFlow}, 1.0f);
    }
    w.random("a.gen.input_linear.weight", {kLatent, kEmbd});
    w.constant("a.gen.out_eos.weight", {kEmbd, 1}, 0.0f);
    w.constant("a.gen.out_eos.bias", {1}, -100.0f); // speech never ends by itself: the frame budget ends it
    w.random("a.gen.wav.quant_out.weight", {kLatent, kEmbd});
    w.random16("a.gen.wav.upsample.weight", {32, 1, kEmbd});
    mimi_block(w, "a.gen.wav.tfm.blk.0.");
    const std::string s = "a.gen.wav.seanet.";
    w.conv(s + "conv_in", {7, kEmbd, kCh}, kCh);
    for (int64_t i = 0; i < 3; ++i) {
        const std::string b = s + "blk." + std::to_string(i) + ".";
        w.conv(b + "scale_conv", {2 * (6 - i), kCh, kCh}, kCh);
        w.conv(b + "res_conv1", {3, kCh, 2}, 2);
        w.conv(b + "res_conv2", {1, 2, kCh}, kCh);
    }
    w.conv(s + "conv_out", {3, kCh, 1}, 1);
    if (speaker_encoder) {
        mimi_block(w, "a.blk.0.");
        w.conv("a.seanet.conv_in", {7, 1, kCh}, kCh);
        for (int64_t i = 0; i < 3; ++i) {
            const std::string b = "a.seanet.blk." + std::to_string(i) + ".";
            w.conv(b + "res_conv1", {3, kCh, 2}, 2);
            w.conv(b + "res_conv2", {1, 2, kCh}, kCh);
            w.conv(b + "scale_conv", {2 * (4 + i), kCh, kCh}, kCh);
        }
        w.conv("a.seanet.conv_out", {3, kCh, kEmbd}, kEmbd);
        w.random16("a.downsample.conv.weight", {32, kEmbd, kLatent});
        w.random("a.speaker_proj.weight", {kLatent, kEmbd});
    }
    w.write(path);
}

} // namespace

const TinySpeechModel & tiny_kokoro() {
    static const TinySpeechModel pair = [] {
        TinySpeechModel p{temp_path("kokoro"), temp_path("kokoro-mmproj")};
        write_kokoro_backbone(p.model, nullptr);
        write_kokoro_mmproj(p.mmproj);
        return p;
    }();
    return pair;
}

std::string write_tiny_kokoro_with_template(const char * tts_template) {
    static int count = 0;
    std::string path = temp_path("kokoro-template" + std::to_string(count++));
    write_kokoro_backbone(path, tts_template);
    return path;
}

const TinySpeechModel & tiny_pocket() {
    static const TinySpeechModel pair = [] {
        TinySpeechModel p{temp_path("pocket"), temp_path("pocket-mmproj")};
        write_pocket_backbone(p.model);
        write_pocket_mmproj(p.mmproj, true);
        return p;
    }();
    return pair;
}

const std::string & tiny_pocket_voices_only_mmproj() {
    static const std::string path = [] {
        std::string p = temp_path("pocket-voices-mmproj");
        write_pocket_mmproj(p, false);
        return p;
    }();
    return path;
}

const std::string & tiny_pocket_clone_only_mmproj() {
    static const std::string path = [] {
        std::string p = temp_path("pocket-clone-mmproj");
        write_pocket_mmproj(p, true, false);
        return p;
    }();
    return path;
}

} // namespace kggml::test
