// make_corpus.cpp - writes the seed corpus of the kggml-llama fuzz targets (issue #204).
//
// Usage: kggml_llama_fuzz_corpus <dir>  ->  <dir>/grammar/seed-*, <dir>/state/seed-*, <dir>/image/seed-*,
//                                         <dir>/audio/seed-*, <dir>/chat_template/seed-*, <dir>/sampler/seed-*,
//                                         <dir>/lora/seed-*
//
// The repository commits no binary fixtures (NOTICE, scripts/ci/verify-licenses.sh): the seeds are generated here at
// test time, in the layouts fuzz_grammar.cpp / fuzz_state.cpp / fuzz_image.cpp / fuzz_audio.cpp read. The state seeds are real
// snapshots of the tiny model's context (tests/tiny_model.cpp), so the fuzzer starts from the accepted format. The
// chat_template seeds wrap the real templates of the llama.cpp submodule (third_party/llama.cpp/models/templates,
// KGGML_TEST_TEMPLATES_DIR, read here: nothing is copied into this repository) plus builtin names and broken templates.
// A crash libFuzzer finds becomes a GoogleTest case in test_sampler.cpp / test_context.cpp / test_mtmd.cpp
// (bytes inline), not a committed file.
#include "../audio_clips.hpp"
#include "fuzz_fixture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace f = kggml::llama::fuzz;

namespace {

using Bytes = std::vector<uint8_t>;

void put(const std::filesystem::path & file, const Bytes & bytes, int & written) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        std::fprintf(stderr, "cannot write %s\n", file.string().c_str());
        std::exit(1);
    }
    ++written;
}

void le16(Bytes & b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v));
    b.push_back(static_cast<uint8_t>(v >> 8));
}

void le32(Bytes & b, uint32_t v) {
    le16(b, v);
    le16(b, v >> 16);
}

/// An uncompressed 24-bit BMP of w x h pixels (rows padded to 4 bytes), the encoded format simplest to write.
Bytes bmp(uint32_t w, uint32_t h) {
    const uint32_t row = (w * 3 + 3) & ~3u;
    Bytes b{'B', 'M'};
    le32(b, 54 + row * h);
    le32(b, 0);
    le32(b, 54);
    le32(b, 40);
    le32(b, w);
    le32(b, h);
    le16(b, 1);
    le16(b, 24);
    le32(b, 0);
    le32(b, row * h);
    le32(b, 2835);
    le32(b, 2835);
    le32(b, 0);
    le32(b, 0);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < row; ++x) {
            b.push_back(static_cast<uint8_t>((x * 31 + y * 17) & 0xFF));
        }
    }
    return b;
}

/// fuzz_chat_template input: flags byte, u16 message length, message, template source.
Bytes chat_seed(uint8_t flags, const std::string & message, const std::string & source) {
    Bytes b{flags};
    le16(b, static_cast<uint32_t>(message.size()));
    b.insert(b.end(), message.begin(), message.end());
    b.insert(b.end(), source.begin(), source.end());
    return b;
}

/// fuzz_image header: format byte, u16 width, u16 height.
Bytes image_header(uint8_t format, uint32_t w, uint32_t h) {
    Bytes b{format};
    le16(b, w);
    le16(b, h);
    return b;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <corpus dir>\n", argv[0]);
        return 2;
    }
    const std::filesystem::path root(argv[1]);
    for (const char * dir : {"grammar", "state", "image", "audio", "chat_template", "sampler", "lora"}) {
        std::filesystem::create_directories(root / dir);
    }
    int written = 0;

    // fuzz_grammar: flags byte (bit 0 explicit "root", bit 1 "start", bits 2-4 sample steps), then GBNF.
    const struct {
        const char * name;
        uint8_t flags;
        const char * gbnf;
    } grammars[] = {
        {"letters", 4 * 5, "root ::= [a-z]+"},
        {"alternatives", 1 | 4 * 3, "root ::= \"ab\" | \"z\" | ( [a-c] \" \" )* \"z\""},
        {"start-symbol", 2 | 4 * 2, "start ::= item (\",\" item)*\nitem ::= [a-z]{1,3}"},
        {"missing-root", 4, "item ::= \"a\""},
        {"left-recursion", 4, "root ::= root \"a\" | \"a\""},
        {"unterminated", 4, "root ::= \"abc"},
        {"json-like", 4 * 7,
         "root ::= object\nobject ::= \"{\" ws ( string \":\" ws value ( \",\" ws string \":\" ws value )* )? \"}\"\n"
         "value ::= object | string | number | \"true\" | \"false\" | \"null\"\n"
         "string ::= \"\\\"\" [^\"\\\\\\x00-\\x1f]* \"\\\"\" ws\nnumber ::= \"-\"? [0-9]+ ( \".\" [0-9]+ )? ws\n"
         "ws ::= [ \\t\\n]*"},
        {"repetition-and-escapes", 4 * 4, "root ::= [\\u0041-\\u005A]? \"\\x7a\" [^\\n]{0,4} # comment"},
        {"empty", 0, ""},
    };
    for (const auto & g : grammars) {
        Bytes b{g.flags};
        for (const char * c = g.gbnf; *c != '\0'; ++c) {
            b.push_back(static_cast<uint8_t>(*c));
        }
        put(root / "grammar" / (std::string("seed-") + g.name), b, written);
    }

    // fuzz_sampler: flags byte, 16 float32, 6 int32, logit biases, NUL-separated DRY breakers (fuzz_sampler.cpp).
    {
        //                         temp  top_p  min_p  rep   freq  pres  dry   base   xtc_p xtc_t typ   sigma range exp
        //                         tau   eta
        const float classic[16] = {0.8f, 0.95f, 0.05f, 1.1f, 0.0f, 0.0f, 0.0f, 1.75f,
                                   0.0f, 0.1f,  1.0f,  0.0f, 0.0f, 1.0f, 5.0f, 0.1f};
        const float all_on[16] = {0.9f, 0.9f, 0.05f, 1.2f, 0.3f, 0.2f, 0.8f, 1.75f,
                                  0.5f, 0.1f, 0.9f,  1.5f, 0.3f, 1.0f, 5.0f, 0.1f};
        const float nan = std::nanf("");
        const float bad[16] = {nan,  INFINITY, -INFINITY, 0.0f, nan,   1.0f, -1.0f, 0.5f,
                               2.0f, 0.9f,     0.0f,      nan,  -1.0f, 0.0f, 0.0f,  0.0f};
        struct SamplerSeed {
            const char * name;
            uint8_t flags;
            const float * floats;
            std::array<int32_t, 5> ints; // top_k, repeat_last_n, dry_allowed_length, dry_penalty_last_n, n_top_logprobs
            std::vector<std::pair<int32_t, float>> biases;
            std::string breakers;
        };
        const std::vector<SamplerSeed> seeds = {
            {"classic", 4 << 4, classic, {40, 64, 2, 64, 0}, {}, ""},
            {"all-on", 7 << 4, all_on, {40, 64, 2, 64, 5}, {{263, 2.0f}, {2, -INFINITY}}, std::string("\n\0:\0*", 5)},
            {"mirostat-v1", 1 | (5 << 4), classic, {0, 64, 2, 64, 3}, {}, ""},
            {"mirostat-v2-default-breakers", 2 | 128 | (5 << 4), all_on, {0, 64, 2, 64, 0}, {}, ""},
            {"greedy-grammar-bias", 4 | 8 | (6 << 4), all_on, {40, 64, 2, 64, 20}, {{261, 40.0f}, {270, 1.0f}}, ""},
            {"out-of-vocabulary-bias", 4 << 4, classic, {40, 64, 2, 64, 0}, {{300, 1.0f}}, ""},
            {"invalid-floats", 3 | (2 << 4), bad, {-5, -2, -1, -1, 21}, {{-1, nan}}, std::string("\0\0", 2)},
        };
        for (const auto & seed : seeds) {
            const float * floats = seed.floats;
            Bytes b{seed.flags};
            for (int i = 0; i < 16; ++i) {
                uint32_t bits = 0;
                std::memcpy(&bits, &floats[i], sizeof(bits));
                le32(b, bits);
            }
            for (const int32_t v : seed.ints) le32(b, static_cast<uint32_t>(v));
            le32(b, static_cast<uint32_t>(seed.biases.size()));
            for (const auto & [token, bias] : seed.biases) {
                le32(b, static_cast<uint32_t>(token));
                uint32_t bits = 0;
                std::memcpy(&bits, &bias, sizeof(bits));
                le32(b, bits);
            }
            b.insert(b.end(), seed.breakers.begin(), seed.breakers.end());
            put(root / "sampler" / (std::string("seed-") + seed.name), b, written);
        }
    }

    // fuzz_state: scope byte (0 whole context, 1 sequence 0, 2 sequence 1, 3 sequence 7; + 4: the Q8_0 KV cache
    // context), then the state bytes.
    {
        // A Q8_0 KV cache state, loaded into the Q8_0 context (scope byte 5) and into the F16 one (1: rejected).
        kggml_llama_context * q8 = f::new_context(true);
        const auto prompt = f::letter_prompt(5);
        f::require(kggml_llama_decode(q8, prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1), "decode q8_0");
        size_t n = 0;
        f::require(kggml_llama_state_size(q8, 0, &n), "state_size q8_0");
        Bytes b(n + 1);
        size_t got = 0;
        f::require(kggml_llama_state_save(q8, 0, b.data() + 1, n, &got), "state_save q8_0");
        b.resize(got + 1);
        b[0] = 5;
        put(root / "state" / "seed-q8_0-seq0", b, written);
        b[0] = 1;
        put(root / "state" / "seed-q8_0-into-f16", b, written);
        kggml_llama_context_free(q8);
    }
    {
        kggml_llama_context * ctx = f::new_context();
        const auto prompt = f::letter_prompt(5);
        f::require(kggml_llama_decode(ctx, prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1), "decode");
        f::require(kggml_llama_decode(ctx, prompt.data(), 2, 0, 1, 1), "decode seq 1");
        const struct {
            const char * name;
            uint8_t scope;
            int32_t seq;
        } scopes[] = {{"context", 0, -1}, {"seq0", 1, 0}, {"seq1", 2, 1}};
        for (const auto & sc : scopes) {
            size_t n = 0;
            f::require(kggml_llama_state_size(ctx, sc.seq, &n), "state_size");
            Bytes b(n + 1);
            size_t got = 0;
            f::require(kggml_llama_state_save(ctx, sc.seq, b.data() + 1, n, &got), "state_save");
            b.resize(got + 1);
            b[0] = sc.scope;
            put(root / "state" / (std::string("seed-") + sc.name), b, written);
            if (sc.seq == 0) {
                Bytes truncated(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(b.size() / 2));
                put(root / "state" / "seed-seq0-truncated", truncated, written);
                Bytes wrong_seq = b;
                wrong_seq[0] = 3;
                put(root / "state" / "seed-seq7", wrong_seq, written);
            }
        }
        kggml_llama_context_free(ctx);
        put(root / "state" / "seed-junk", Bytes{1, 'n', 'o', 't', ' ', 'a', ' ', 's', 't', 'a', 't', 'e'}, written);
    }

    // fuzz_image: format byte (bit 0: encoded), u16 width, u16 height (RGB), then the image bytes.
    auto rgb = [&](const char * name, uint32_t w, uint32_t h, size_t bytes) {
        Bytes b = image_header(0, w, h);
        for (size_t i = 0; i < bytes; ++i) {
            b.push_back(static_cast<uint8_t>(i * 7));
        }
        put(root / "image" / (std::string("seed-") + name), b, written);
    };
    rgb("rgb-28x28", 28, 28, 28 * 28 * 3);
    rgb("rgb-5x3", 5, 3, 5 * 3 * 3);
    rgb("rgb-1x1", 1, 1, 3);
    rgb("rgb-size-mismatch", 8, 8, 8 * 8 * 3 - 1);
    rgb("rgb-zero-width", 0, 4, 0);
    auto encoded = [&](const char * name, const Bytes & payload) {
        Bytes b = image_header(1, 0, 0);
        b.insert(b.end(), payload.begin(), payload.end());
        put(root / "image" / (std::string("seed-") + name), b, written);
    };
    encoded("bmp-28x28", bmp(28, 28));
    encoded("bmp-7x2", bmp(7, 2));
    const Bytes full = bmp(16, 16);
    encoded("bmp-truncated", Bytes(full.begin(), full.begin() + 80));
    encoded("not-an-image", Bytes{'G', 'I', 'F', '8', '9', 'a', 0, 0});

    // fuzz_audio: kind byte (0 PCM F32, 1 PCM S16, 2 encoded), u32 sample rate, u8 channels, then the clip bytes. WAV
    // and FLAC seeds are built in memory (tests/audio_clips.hpp); there is no MP3 seed (no encoder to write one with).
    {
        auto audio = [&](const char * name, uint8_t kind, uint32_t rate, uint8_t channels, const Bytes & payload) {
            Bytes b{kind};
            le32(b, rate);
            b.push_back(channels);
            b.insert(b.end(), payload.begin(), payload.end());
            put(root / "audio" / (std::string("seed-") + name), b, written);
        };
        auto raw = [](const auto & samples) {
            const auto * p = reinterpret_cast<const uint8_t *>(samples.data());
            return Bytes(p, p + samples.size() * sizeof(samples[0]));
        };
        const auto clip = kggml::test::sweep(0.1, 16000);
        const auto s16 = kggml::test::to_s16(clip);
        audio("f32-16k-mono", 0, 16000, 1, raw(clip));
        audio("f32-48k-stereo", 0, 48000, 2, raw(kggml::test::duplicate_channels(kggml::test::sweep(0.05, 48000), 2)));
        audio("s16-16k-mono", 1, 16000, 1, raw(s16));
        audio("s16-8k-mono", 1, 8000, 1, raw(kggml::test::to_s16(kggml::test::sweep(0.1, 8000))));
        audio("s16-44k-quad", 1, 44100, 4, raw(kggml::test::duplicate_channels(s16, 4)));
        audio("f32-one-sample", 0, 16000, 1, raw(std::vector<float>{0.25f}));
        audio("f32-bad-rate", 0, 999, 1, raw(clip));
        audio("s16-bad-size", 1, 16000, 2, Bytes{1, 2, 3, 4, 5, 6});
        audio("wav-16k-mono", 2, 0, 0, kggml::test::wav_s16(s16, 16000, 1));
        audio("wav-22k-stereo", 2, 0, 0,
              kggml::test::wav_s16(
                  kggml::test::duplicate_channels(kggml::test::to_s16(kggml::test::sweep(0.05, 22050)), 2), 22050, 2));
        audio("flac-16k-mono", 2, 0, 0, kggml::test::flac_mono_s16(s16, 16000));
        audio("flac-declares-hours", 2, 0, 0,
              kggml::test::flac_mono_s16(std::vector<int16_t>(s16.begin(), s16.begin() + 64), 16000,
                                         uint64_t{4} * 3600 * 16000));
        audio("not-audio", 2, 0, 0, bmp(4, 4));
    }

    // fuzz_chat_template: flags (bit 0 generation prompt, bits 1-2 enable_thinking, bit 3 BUILTIN, bit 4 variables,
    // bits 5-6 role of the third message), u16 message length, message, template source.
    {
        std::vector<std::filesystem::path> templates;
        for (const auto & entry : std::filesystem::directory_iterator(KGGML_TEST_TEMPLATES_DIR)) {
            if (entry.path().extension() == ".jinja") templates.push_back(entry.path());
        }
        std::sort(templates.begin(), templates.end());
        if (templates.empty()) {
            std::fprintf(stderr, "no chat templates in %s\n", KGGML_TEST_TEMPLATES_DIR);
            return 1;
        }
        uint8_t flags = 0;
        for (const auto & path : templates) {
            // A template that cannot be read fails the corpus instead of seeding a truncated or empty source.
            std::error_code size_error;
            const auto size = std::filesystem::file_size(path, size_error);
            std::ifstream in(path, std::ios::binary);
            if (size_error || !in) {
                std::fprintf(stderr, "cannot open chat template %s\n", path.string().c_str());
                return 1;
            }
            std::string source(static_cast<std::size_t>(size), '\0');
            in.read(source.data(), static_cast<std::streamsize>(source.size()));
            if (in.bad() || static_cast<std::size_t>(in.gcount()) != source.size()) {
                std::fprintf(stderr, "cannot read chat template %s\n", path.string().c_str());
                return 1;
            }
            if (source.size() + 64 > 65536) continue; // over the target's input limit
            // Cycle generation prompt / thinking / variables; the third message alternates assistant and user.
            const uint8_t seed_flags = static_cast<uint8_t>((flags & 0x17) | ((flags & 1) != 0 ? 0x40 : 0x20));
            put(root / "chat_template" / ("seed-" + path.stem().string()),
                chat_seed(seed_flags, "How are you?", source), written);
            ++flags;
        }
        const struct {
            const char * name;
            uint8_t flags;
            const char * message;
            const char * source;
        } chats[] = {
            {"tiny", 1 | 0x40, "ab z", kggml::test::kTinyChatTemplate},
            {"builtin-chatml", 1 | 8 | 0x40, "Hi", "chatml"},
            {"builtin-llama3-auto", 1 | 0x20, "Hi", "llama3"},
            {"builtin-unknown", 8 | 0x40, "Hi", "not-a-builtin-format"},
            {"invalid-role", 0x60, "Hi", "{{ messages | length }}"},
            {"raise", 1 | 0x40, "Hi", "{{ raise_exception('nope: ' ~ messages[0].content) }}"},
            {"unterminated", 1, "", "{% for m in messages %}{{ m.content "},
            {"recursion", 1 | 0x40, "", "{% macro f(n) %}{{ f(n + 1) }}{% endmacro %}{{ f(0) }}"},
            // Templates that exceed the engine's execution budget (#335): loops, growth, size arguments.
            {"budget-nested-loops", 1 | 0x40, "",
             "{% for i in range(100000) %}{% for j in range(100000) %}{% endfor %}{% endfor %}"},
            {"budget-doubling", 1 | 0x40, "x",
             "{% set ns = namespace(s=messages[0].content) %}{% for i in range(64) %}{% set ns.s = ns.s ~ ns.s %}"
             "{% endfor %}{{ ns.s | length }}"},
            {"budget-repeat", 1 | 0x40, "", "{{ ('x' * 10000000000) | length }}"},
            {"budget-range", 1 | 0x40, "", "{{ range(10000000000) | length }}"},
            {"budget-indent", 1 | 0x40, "a\nb", "{{ messages[0].content | indent(10000000000) }}"},
            {"budget-join", 1 | 0x40, "", "{{ range(100000) | join('x' * 100000) }}"},
            {"budget-replace", 1 | 0x40, "abc", "{{ messages[0].content.replace('', 'y' * 100000000) }}"},
            {"budget-tojson", 1 | 0x40, "", "{{ range(100000) | list | tojson(indent=100000) }}"},
            {"filters", 1 | 2 | 16 | 0x40, "  MiXeD  ",
             "{% for m in messages %}{{ m.content | trim | lower | tojson }}{{ x is none }}"
             "{{ tools | length }}{% endfor %}{{ strftime_now('%Y') }}{{ date_string }}"},
            {"typed-content", 0x40, "parts", "{% for m in messages %}{{ m.content[0].text }}{% endfor %}"},
            {"utf8", 1 | 4 | 0x20,
             "a\xC3\xA9\xF0\x9F\x98\x80"
             "b",
             "{{ messages[2].content | upper }}"},
        };
        for (const auto & c : chats) {
            put(root / "chat_template" / (std::string("seed-") + c.name), chat_seed(c.flags, c.message, c.source),
                written);
        }
    }

    // fuzz_lora: whole adapter files, every variant of the tiny adapter (tests/tiny_model.cpp, #296).
    {
        const struct {
            const char * name;
            kggml::test::TinyLora variant;
        } loras[] = {
            {"valid", kggml::test::TinyLora::VALID},           {"wrong-shape", kggml::test::TinyLora::WRONG_SHAPE},
            {"wrong-arch", kggml::test::TinyLora::WRONG_ARCH}, {"not-adapter", kggml::test::TinyLora::NOT_ADAPTER},
            {"alora", kggml::test::TinyLora::ALORA},           {"truncated", kggml::test::TinyLora::TRUNCATED},
        };
        for (const auto & l : loras) {
            std::ifstream in(kggml::test::tiny_lora_path(l.variant), std::ios::binary);
            const Bytes bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            put(root / "lora" / (std::string("seed-") + l.name), bytes, written);
        }
    }

    std::printf("wrote %d seed(s) to %s\n", written, root.string().c_str());
    return 0;
}
