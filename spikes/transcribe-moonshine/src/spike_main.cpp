// Spike #401 timing driver (throwaway). Loads a Moonshine streaming GGUF through transcribe.cpp built on
// :kggml-runtime's ggml, then times (1) an offline transcribe_run over the whole clip and (2) a stream fed in
// 20 ms chunks (the shape of :benchmarks' whisper-<model>-stream workload), printing one KGGML_SPIKE line each.
//
//   kggml-transcribe-spike <model.gguf> <16 kHz mono s16 wav> [threads=4] [runs=3] [chunk_ms=20] [min_decode_interval_ms=-1]
#include "transcribe.h"
#include "transcribe/moonshine_streaming.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Minimal RIFF reader: 16-bit PCM, 16 kHz, mono (jfk.wav). Not part of the spike's subject.
bool read_wav(const char * path, std::vector<float> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        return false;
    }
    size_t   pos      = 12;
    uint16_t channels = 0;
    uint16_t bits     = 0;
    uint32_t rate     = 0;
    while (pos + 8 <= bytes.size()) {
        uint32_t size = 0;
        std::memcpy(&size, bytes.data() + pos + 4, 4);
        const char * id = bytes.data() + pos;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            std::memcpy(&channels, bytes.data() + pos + 10, 2);
            std::memcpy(&rate, bytes.data() + pos + 12, 4);
            std::memcpy(&bits, bytes.data() + pos + 22, 2);
        } else if (std::memcmp(id, "data", 4) == 0) {
            if (channels != 1 || bits != 16 || rate != 16000) {
                std::fprintf(stderr, "need 16 kHz mono s16 (got %u ch, %u bit, %u Hz)\n", channels, bits, rate);
                return false;
            }
            const size_t n = std::min<size_t>(size, bytes.size() - pos - 8) / 2;
            out.resize(n);
            for (size_t i = 0; i < n; ++i) {
                int16_t s = 0;
                std::memcpy(&s, bytes.data() + pos + 8 + 2 * i, 2);
                out[i] = static_cast<float>(s) / 32768.0f;
            }
            return true;
        }
        pos += 8 + size + (size & 1U);
    }
    return false;
}

bool check(transcribe_status st, const char * what) {
    if (st != TRANSCRIBE_OK) {
        std::fprintf(stderr, "%s: %s\n", what, transcribe_status_string(st));
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s model.gguf audio.wav [threads=4] [runs=3]\n", argv[0]);
        return 2;
    }
    const int threads = argc > 3 ? std::atoi(argv[3]) : 4;
    const int runs    = argc > 4 ? std::atoi(argv[4]) : 3;
    const int chunk_ms = argc > 5 ? std::atoi(argv[5]) : 20;
    const int min_dec  = argc > 6 ? std::atoi(argv[6]) : -1;
    const size_t chunk = static_cast<size_t>(chunk_ms) * 16;

    std::vector<float> pcm;
    if (!read_wav(argv[2], pcm)) {
        std::fprintf(stderr, "cannot read %s\n", argv[2]);
        return 1;
    }
    const double clip_ms = static_cast<double>(pcm.size()) / 16.0;

    if (!check(transcribe_init_backends_default(), "init_backends")) {
        return 1;
    }

    transcribe_model_load_params lp;
    transcribe_model_load_params_init(&lp);
    lp.backend = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * model = nullptr;
    auto               t0    = Clock::now();
    if (!check(transcribe_model_load_file(argv[1], &lp, &model), "model_load_file")) {
        return 1;
    }
    const double load_ms = ms_since(t0);

    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    sp.n_threads                  = threads;
    transcribe_session * session  = nullptr;
    if (!check(transcribe_session_init(model, &sp, &session), "session_init")) {
        return 1;
    }

    // Warm-up, then the median of `runs` offline runs.
    std::vector<double> offline;
    std::string         text;
    for (int i = 0; i <= runs; ++i) {
        t0 = Clock::now();
        if (!check(transcribe_run(session, pcm.data(), static_cast<int>(pcm.size()), nullptr), "run")) {
            return 1;
        }
        if (i > 0) {
            offline.push_back(ms_since(t0));
        }
        text = transcribe_full_text(session);
    }
    std::sort(offline.begin(), offline.end());
    std::printf("KGGML_SPIKE workload=offline threads=%d loadMs=%.1f transcribeMs=%.1f rtf=%.3f text=\"%s\"\n", threads,
                load_ms, offline[offline.size() / 2], offline[offline.size() / 2] / clip_ms, text.c_str());

    // Streaming in chunk_ms chunks (20 ms = 320 samples, like the whisper-<model>-stream benchmark).
    transcribe_moonshine_streaming_stream_ext ext;
    transcribe_moonshine_streaming_stream_ext_init(&ext);
    ext.min_decode_interval_ms = min_dec;
    transcribe_stream_params stp;
    transcribe_stream_params_init(&stp);
    stp.family = &ext.ext;
    double max_feed_ms = 0.0;
    std::vector<double> streamed;
    std::vector<double> finalize_ms;
    for (int i = 0; i <= runs; ++i) {
        t0 = Clock::now();
        if (!check(transcribe_stream_begin(session, nullptr, &stp), "stream_begin")) {
            return 1;
        }
        for (size_t off = 0; off < pcm.size(); off += chunk) {
            const int n  = static_cast<int>(std::min<size_t>(chunk, pcm.size() - off));
            const auto tc = Clock::now();
            if (!check(transcribe_stream_feed(session, pcm.data() + off, n, nullptr), "stream_feed")) {
                return 1;
            }
            if (i > 0) {
                max_feed_ms = std::max(max_feed_ms, ms_since(tc));
            }
        }
        const auto tf = Clock::now();
        if (!check(transcribe_stream_finalize(session, nullptr), "stream_finalize")) {
            return 1;
        }
        if (i > 0) {
            streamed.push_back(ms_since(t0));
            finalize_ms.push_back(ms_since(tf));
        }
        transcribe_stream_text st;
        transcribe_stream_text_init(&st);
        if (check(transcribe_stream_get_text(session, &st), "stream_get_text") && st.full_text != nullptr) {
            text = st.full_text;
        }
    }
    std::sort(streamed.begin(), streamed.end());
    std::sort(finalize_ms.begin(), finalize_ms.end());
    std::printf("KGGML_SPIKE workload=stream chunkMs=%d minDecodeIntervalMs=%d threads=%d streamMs=%.1f finalizeMs=%.1f "
                "maxFeedMs=%.1f rtf=%.3f text=\"%s\"\n",
                chunk_ms, min_dec, threads, streamed[streamed.size() / 2], finalize_ms[finalize_ms.size() / 2], max_feed_ms,
                streamed[streamed.size() / 2] / clip_ms, text.c_str());

    transcribe_session_free(session);
    transcribe_model_free(model);
    return 0;
}
