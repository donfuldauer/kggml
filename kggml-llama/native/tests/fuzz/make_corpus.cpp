// make_corpus.cpp - writes the seed corpus of the kggml-llama fuzz targets (issue #204).
//
// Usage: kggml_llama_fuzz_corpus <dir>  ->  <dir>/grammar/seed-*, <dir>/state/seed-*, <dir>/image/seed-*
//
// The repository commits no binary fixtures (NOTICE, scripts/ci/verify-licenses.sh): the seeds are generated here at
// test time, in the layouts fuzz_grammar.cpp / fuzz_state.cpp / fuzz_image.cpp read. The state seeds are real
// snapshots of the tiny model's context (tests/tiny_model.cpp), so the fuzzer starts from the accepted format.
// A crash libFuzzer finds becomes a GoogleTest case in test_sampler.cpp / test_context.cpp / test_mtmd.cpp
// (bytes inline), not a committed file.
#include "fuzz_fixture.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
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
    for (const char * dir : {"grammar", "state", "image"}) {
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

    // fuzz_state: scope byte (0 whole context, 1 sequence 0, 2 sequence 1, 3 sequence 7), then the state bytes.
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

    std::printf("wrote %d seed(s) to %s\n", written, root.string().c_str());
    return 0;
}
