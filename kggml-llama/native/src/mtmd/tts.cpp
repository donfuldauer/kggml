// tts.cpp - extern "C" speech synthesis of the multimodal add-on (kggml_llama_mtmd_tts.h, #414) on libmtmd's audio
// generation helper (mtmd_helper_gen_audio_*, tools/mtmd/mtmd-helper-gen.cpp). docs/spikes/TTS.md has the model choice
// and the measurements behind the constants here.
#include "kggml_llama_mtmd_tts.h"

#include "guard.hpp"
#include "kggml_llama_addon.h"
#include "media.hpp"

#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace kggml::llama_mtmd {
namespace {

/// Context positions: enough for a Pocket TTS chunk of KGGML_LLAMA_MTMD_TTS_MAX_TEXT_BYTES tokens with its frame budget
/// (12.5 frames per second, a third of a second per token) and a 30 s speaker clip.
constexpr uint32_t kContext = 2048;
constexpr uint32_t kBatch = 512;

/// Graph nodes computed between two abort checks (about 15 ms of Kokoro's decoder on a desktop CPU, at no measurable
/// cost).
constexpr int kNodesPerAbortCheck = 8;

struct ModelDeleter {
    void operator()(kggml_llama_model * m) const noexcept { kggml_llama_model_free(m); }
};
struct ContextDeleter {
    void operator()(kggml_llama_context * c) const noexcept { kggml_llama_context_free(c); }
};
struct ProjectorDeleter {
    void operator()(mtmd_context * c) const noexcept { mtmd_free(c); }
};
struct PromptDeleter {
    void operator()(kggml_llama_addon_tts_prompt * p) const noexcept { kggml_llama_addon_tts_prompt_free(p); }
};
struct GeneratorDeleter {
    void operator()(mtmd_helper_gen_audio * g) const noexcept { mtmd_helper_gen_audio_free(g); }
};

} // namespace
} // namespace kggml::llama_mtmd

struct kggml_llama_mtmd_tts {
    kggml::llama_mtmd::LiveCounter live;
    // Destroyed in reverse order: the generator before what it uses, the model last.
    std::unique_ptr<kggml_llama_model, kggml::llama_mtmd::ModelDeleter> model;
    std::unique_ptr<kggml_llama_context, kggml::llama_mtmd::ContextDeleter> context;
    std::unique_ptr<mtmd_context, kggml::llama_mtmd::ProjectorDeleter> projector;
    std::unique_ptr<kggml_llama_addon_tts_prompt, kggml::llama_mtmd::PromptDeleter> prompt; // NULL: the text is it
    std::unique_ptr<mtmd_helper_gen_audio, kggml::llama_mtmd::GeneratorDeleter> generator;

    kggml_llama_mtmd_tts_info info{};
    int32_t speaker_rate = 0; // sample rate of the speaker encoder

    int nodes = 0;                  // projector graph nodes since the last abort check
    bool active = false;            // a segment is being spoken
    const float * hidden = nullptr; // backbone state the next frame is generated from
    std::vector<float> samples;     // what the last kggml_llama_mtmd_tts_next() returned

    kggml_llama_mtmd_tts() = default;
    kggml_llama_mtmd_tts(const kggml_llama_mtmd_tts &) = delete;
    kggml_llama_mtmd_tts & operator=(const kggml_llama_mtmd_tts &) = delete;
    kggml_llama_mtmd_tts(kggml_llama_mtmd_tts &&) = delete;
    kggml_llama_mtmd_tts & operator=(kggml_llama_mtmd_tts &&) = delete;
    ~kggml_llama_mtmd_tts() = default;
};

namespace kggml::llama_mtmd {
namespace {

bool aborted(const kggml_llama_mtmd_tts & tts) noexcept {
    return kggml_llama_abort_requested(tts.context.get()) != 0;
}

/// Eval callback of the projector's graphs: ends a graph early after an abort request. ggml's scheduler then still
/// reports success, so every caller checks aborted() itself and never uses what the graph was to compute.
bool abort_eval(ggml_tensor * /*node*/, bool ask, void * user_data) {
    auto & tts = *static_cast<kggml_llama_mtmd_tts *>(user_data);
    if (!ask) return !aborted(tts);
    if (++tts.nodes < kNodesPerAbortCheck) return false;
    tts.nodes = 0;
    return true;
}

/// An engine call's failure with its message, as this library's error.
kggml_status engine_error(kggml_status status) {
    const char * reason = kggml_llama_last_error();
    return fail(status, reason != nullptr && reason[0] != '\0' ? reason : "the llama engine failed");
}

kggml_status cancelled() {
    return fail(KGGML_STATUS_CANCELLED, "speech synthesis cancelled");
}

kggml_llama_mtmd_tts_params default_tts_params() {
    kggml_llama_mtmd_tts_params p{};
    p.backend = KGGML_BACKEND_CPU;
    p.gpu_layers = -1;
    p.n_threads = 0;
    p.flash_attn = -1;
    p.use_mmap = 1;
    return p;
}

kggml_status check_tts(const kggml_llama_mtmd_tts * tts) {
    if (tts == nullptr || !tts->generator) return fail(KGGML_STATUS_INVALID_ARGUMENT, "tts is NULL");
    return KGGML_STATUS_OK;
}

kggml_status load_model(const char * path, const kggml_llama_mtmd_tts_params & p, kggml_llama_mtmd_tts & tts) {
    kggml_llama_model_params mp{};
    if (const auto s = kggml_llama_model_default_params(&mp); s != KGGML_STATUS_OK) return engine_error(s);
    mp.backend = p.backend;
    mp.gpu_layers = p.gpu_layers;
    mp.use_mmap = p.use_mmap;
    kggml_llama_model * model = nullptr;
    if (const auto s = kggml_llama_model_load(path, &mp, &model); s != KGGML_STATUS_OK) return engine_error(s);
    tts.model.reset(model);
    return KGGML_STATUS_OK;
}

kggml_status create_context(const kggml_llama_mtmd_tts_params & p, kggml_llama_mtmd_tts & tts) {
    kggml_llama_context_params cp{};
    if (const auto s = kggml_llama_context_default_params(&cp); s != KGGML_STATUS_OK) return engine_error(s);
    const auto trained =
        static_cast<uint32_t>(std::max(llama_model_n_ctx_train(kggml_llama_addon_model(tts.model.get())), int32_t{1}));
    cp.n_ctx = std::min(kContext, trained);
    cp.n_batch = std::min(kBatch, cp.n_ctx);
    cp.n_ubatch = cp.n_batch;
    cp.n_threads = p.n_threads;
    cp.flash_attn = p.flash_attn;
    cp.embeddings = 1; // the generator reads the backbone's hidden states
    cp.pooling = KGGML_LLAMA_POOLING_NONE;
    kggml_llama_context * context = nullptr;
    if (const auto s = kggml_llama_context_create(tts.model.get(), &cp, &context); s != KGGML_STATUS_OK) {
        return engine_error(s);
    }
    tts.context.reset(context);
    return KGGML_STATUS_OK;
}

/// Picks the voice of a segment: a predefined one, the caller's clip, or (neither given) the model's default.
/// `out_name` is the predefined voice's name, "" for a clip.
kggml_status pick_voice(const kggml_llama_mtmd_tts & tts, const kggml_llama_mtmd_tts_options & options, BitmapPtr & out,
                        std::string & out_name) {
    if (options.speaker != nullptr) {
        if (options.voice != nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "voice and speaker are both set; give one of them");
        }
        if (tts.info.speaker_reference == 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        "this speech model cannot clone a voice (no speaker encoder); use one of its voices");
        }
        const kggml_llama_media & clip = *options.speaker;
        const std::string where = "speaker: ";
        if (clip.kind != KGGML_LLAMA_MEDIA_AUDIO_PCM_F32 && clip.kind != KGGML_LLAMA_MEDIA_AUDIO_PCM_S16) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "speaker: the clip must be PCM");
        }
        if (clip.data == nullptr || clip.size == 0) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "speaker: data is NULL or empty");
        }
        if (const auto s = make_pcm_bitmap(tts.speaker_rate, clip, where, out); s != KGGML_STATUS_OK) return s;
        if (!out) return fail(KGGML_STATUS_OUT_OF_MEMORY, "speaker: bitmap allocation failed");
        const auto limit = static_cast<uint64_t>(tts.speaker_rate) * uint64_t{KGGML_LLAMA_MTMD_TTS_MAX_SPEAKER_SECONDS};
        if (mtmd_bitmap_get_nx(out.get()) > limit) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, ("speaker: the clip is longer than " +
                                                        std::to_string(KGGML_LLAMA_MTMD_TTS_MAX_SPEAKER_SECONDS) + " s")
                                                           .c_str());
        }
        return KGGML_STATUS_OK;
    }
    const char * name = options.voice != nullptr ? options.voice : mtmd_gen_audio_voice_name(tts.projector.get(), 0);
    if (name == nullptr) {
        // Pocket TTS files with a speaker encoder may come without voices; unconditioned, they speak near silence.
        return fail(KGGML_STATUS_INVALID_ARGUMENT, "the model has no predefined voices; give it a speaker clip");
    }
    out.reset(mtmd_gen_audio_get_voice(tts.projector.get(), name));
    if (!out) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, ("the model has no voice '" + std::string(name) + "' (" +
                                                    std::to_string(tts.info.n_voices) + " predefined voices)")
                                                       .c_str());
    }
    out_name = name;
    return KGGML_STATUS_OK;
}

kggml_status begin(kggml_llama_mtmd_tts & tts, const char * text, size_t text_len,
                   const kggml_llama_mtmd_tts_options & options) {
    tts.active = false;
    tts.hidden = nullptr;
    tts.samples.clear();
    if (aborted(tts)) return cancelled();

    BitmapPtr voice;
    std::string voice_name;
    if (const auto s = pick_voice(tts, options, voice, voice_name); s != KGGML_STATUS_OK) return s;

    const char * prompt = text;
    size_t prompt_len = text_len;
    if (tts.prompt) {
        const auto s = kggml_llama_addon_tts_prompt_render(tts.prompt.get(), text, text_len, options.language,
                                                           voice_name.c_str(), &prompt, &prompt_len);
        if (s != KGGML_STATUS_OK) return engine_error(s);
    }

    llama_context * lctx = kggml_llama_addon_context(tts.context.get());
    if (const auto s = kggml_llama_memory_clear(tts.context.get()); s != KGGML_STATUS_OK) return engine_error(s);

    mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
    inp.stream = true;
    inp.prompt = prompt;
    inp.prompt_len = prompt_len;
    inp.speaker_ref = voice.get();
    inp.lang = options.language;
    inp.seed = options.seed;
    inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
    const int32_t accepted = mtmd_helper_gen_audio_set_input(tts.generator.get(), &inp);
    if (aborted(tts)) return cancelled();
    if (accepted != 0) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT,
                    "the speech model has no sounds for this text or cannot use the voice "
                    "(see the llama.cpp log)");
    }
    kggml_llama_addon_context_begin_decode(tts.context.get());
    const auto n_batch = static_cast<int32_t>(llama_n_batch(lctx));
    for (;;) {
        const int32_t left = mtmd_helper_gen_audio_step_prompt(tts.generator.get(), n_batch);
        if (aborted(tts)) return cancelled();
        if (left < 0) return fail(KGGML_STATUS_NATIVE_FAILURE, "the speech model could not process the text");
        if (left == 0) break;
    }
    tts.hidden = llama_get_embeddings_ith(lctx, -1);
    tts.active = true;
    return KGGML_STATUS_OK;
}

/// Moves the audio the generator finished since the last call into tts.samples.
kggml_status collect(kggml_llama_mtmd_tts & tts) {
    const char * data = nullptr;
    size_t bytes = 0;
    int32_t rate = 0;
    if (mtmd_helper_gen_audio_get_output(tts.generator.get(), &rate, &data, &bytes, nullptr) != 0) {
        return fail(KGGML_STATUS_NATIVE_FAILURE, "the speech model produced no audio");
    }
    if (bytes == 0) return KGGML_STATUS_OK;
    tts.samples.resize(bytes / sizeof(float));
    std::memcpy(tts.samples.data(), data, tts.samples.size() * sizeof(float));
    for (float & v : tts.samples) v = std::isfinite(v) ? std::clamp(v, -1.0f, 1.0f) : 0.0f;
    return KGGML_STATUS_OK;
}

kggml_status next(kggml_llama_mtmd_tts & tts, bool & done) {
    tts.samples.clear();
    while (tts.samples.empty()) {
        const float * hidden = nullptr;
        bool stop = false;
        // Neither family samples a backbone token. Each ends by itself: Kokoro at once, Pocket TTS at its
        // end-of-speech score or a frame budget that follows from the text length.
        const int32_t ret =
            mtmd_helper_gen_audio_step_gen(tts.generator.get(), LLAMA_TOKEN_NULL, tts.hidden, &hidden, &stop);
        if (aborted(tts)) return cancelled();
        if (ret != 0) return fail(KGGML_STATUS_NATIVE_FAILURE, "the speech model failed to generate a frame");
        tts.hidden = hidden;
        const bool last = stop || hidden == nullptr;
        if (last && mtmd_helper_gen_audio_flush(tts.generator.get()) != 0 && !aborted(tts)) {
            return fail(KGGML_STATUS_NATIVE_FAILURE, "the speech model failed to decode the audio");
        }
        if (aborted(tts)) return cancelled();
        if (const auto s = collect(tts); s != KGGML_STATUS_OK) return s;
        if (last) {
            done = true;
            break;
        }
    }
    return KGGML_STATUS_OK;
}

} // namespace
} // namespace kggml::llama_mtmd

using kggml::llama_mtmd::fail;
using kggml::llama_mtmd::guarded;

extern "C" {

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tts_default_params(kggml_llama_mtmd_tts_params * params) {
    return guarded(__func__, [&] {
        if (params == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "params is NULL");
        *params = kggml::llama_mtmd::default_tts_params();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tts_load(const char * model_path, const char * mmproj_path,
                                                            const kggml_llama_mtmd_tts_params * params,
                                                            kggml_llama_mtmd_tts ** out_tts) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_tts == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_tts is NULL");
        *out_tts = nullptr;
        const kggml_llama_mtmd_tts_params p = params != nullptr ? *params : kggml::llama_mtmd::default_tts_params();

        auto tts = std::make_unique<kggml_llama_mtmd_tts>();
        if (const auto s = kggml::llama_mtmd::load_model(model_path, p, *tts); s != KGGML_STATUS_OK) return s;
        if (const auto s = kggml::llama_mtmd::create_context(p, *tts); s != KGGML_STATUS_OK) return s;

        kggml_llama_mtmd_params pp{};
        if (const auto s = kggml_llama_mtmd_default_params(&pp); s != KGGML_STATUS_OK) return s;
        pp.backend = kggml_llama_addon_model_backend(tts->model.get());
        pp.n_threads = p.n_threads;
        pp.flash_attn = p.flash_attn;
        mtmd_context * projector = nullptr;
        if (const auto s = kggml::llama_mtmd::init_projector(tts->model.get(), mmproj_path, &pp,
                                                             kggml::llama_mtmd::abort_eval, tts.get(), &projector);
            s != KGGML_STATUS_OK) {
            return s;
        }
        tts->projector.reset(projector);

        const mtmd_gen_audio_info audio = mtmd_gen_audio_get_info(projector);
        if ((audio.type != MTMD_GEN_AUDIO_TYPE_KOKORO && audio.type != MTMD_GEN_AUDIO_TYPE_POCKETTTS) ||
            audio.n_channels != 1 || audio.sample_rate <= 0) {
            return fail(
                KGGML_STATUS_MODEL_LOAD_FAILED,
                (std::string("'") + mmproj_path + "' is not a supported speech model (Kokoro or Pocket TTS)").c_str());
        }
        // llama.cpp compares only the widths of the two files.
        const char * family = audio.type == MTMD_GEN_AUDIO_TYPE_KOKORO ? "kokoro" : "pockettts";
        char arch[32] = {};
        if (llama_model_meta_val_str(kggml_llama_addon_model(tts->model.get()), "general.architecture", arch,
                                     sizeof(arch)) < 0 ||
            std::string_view(arch) != family) {
            return fail(KGGML_STATUS_MODEL_LOAD_FAILED, (std::string("'") + mmproj_path + "' is the projector of a '" +
                                                         family + "' model, not of a '" + arch + "' model")
                                                            .c_str());
        }
        const mtmd_helper_cap cap = mtmd_helper_get_capabilities(kggml_llama_addon_model(tts->model.get()), projector);
        tts->speaker_rate = mtmd_get_audio_sample_rate(projector);
        tts->info.sample_rate = audio.sample_rate;
        tts->info.n_voices = audio.n_voices;
        tts->info.speaker_reference = cap.audio_gen_spk_ref && cap.audio && tts->speaker_rate > 0 ? 1 : 0;

        kggml_llama_addon_tts_prompt * prompt = nullptr;
        if (kggml_llama_addon_tts_prompt_init(tts->model.get(), &prompt) != KGGML_STATUS_OK) {
            return kggml::llama_mtmd::engine_error(KGGML_STATUS_MODEL_LOAD_FAILED);
        }
        tts->prompt.reset(prompt);

        tts->generator.reset(mtmd_helper_gen_audio_init(kggml_llama_addon_context(tts->context.get()), projector));
        if (!tts->generator) return fail(KGGML_STATUS_MODEL_LOAD_FAILED, "the speech pipeline could not be created");
        *out_tts = tts.release();
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_tts_free(kggml_llama_mtmd_tts * tts) {
    try {
        delete tts;
    } catch (...) { // NOLINT(bugprone-empty-catch): a C ABI free() must swallow everything
    }
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tts_get_info(const kggml_llama_mtmd_tts * tts,
                                                                kggml_llama_mtmd_tts_info * out_info) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama_mtmd::check_tts(tts); s != KGGML_STATUS_OK) return s;
        if (out_info == nullptr) return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_info is NULL");
        *out_info = tts->info;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API const char * kggml_llama_mtmd_tts_voice_name(const kggml_llama_mtmd_tts * tts, int32_t index) {
    try {
        return tts != nullptr && tts->projector ? mtmd_gen_audio_voice_name(tts->projector.get(), index) : nullptr;
    } catch (...) {
        return nullptr;
    }
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tts_begin(kggml_llama_mtmd_tts * tts, const char * text,
                                                             size_t text_len,
                                                             const kggml_llama_mtmd_tts_options * options) {
    return guarded(__func__, [&]() -> kggml_status {
        if (const auto s = kggml::llama_mtmd::check_tts(tts); s != KGGML_STATUS_OK) return s;
        if (text == nullptr || text_len == 0) return fail(KGGML_STATUS_INVALID_ARGUMENT, "text is NULL or empty");
        if (text_len > KGGML_LLAMA_MTMD_TTS_MAX_TEXT_BYTES) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT,
                        ("the text has " + std::to_string(text_len) + " bytes; at most " +
                         std::to_string(KGGML_LLAMA_MTMD_TTS_MAX_TEXT_BYTES) + " are spoken per call")
                            .c_str());
        }
        kggml_llama_mtmd_tts_options o{};
        o.seed = UINT32_MAX;
        if (options != nullptr) o = *options;
        return kggml::llama_mtmd::begin(*tts, text, text_len, o);
    });
}

KGGML_LLAMA_MTMD_API kggml_status kggml_llama_mtmd_tts_next(kggml_llama_mtmd_tts * tts, const float ** out_samples,
                                                            size_t * out_n, int32_t * out_done) {
    return guarded(__func__, [&]() -> kggml_status {
        if (out_samples == nullptr || out_n == nullptr || out_done == nullptr) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "out_samples / out_n / out_done is NULL");
        }
        *out_samples = nullptr;
        *out_n = 0;
        *out_done = 1;
        if (const auto s = kggml::llama_mtmd::check_tts(tts); s != KGGML_STATUS_OK) return s;
        if (!tts->active) {
            return fail(KGGML_STATUS_INVALID_ARGUMENT, "no segment was started (kggml_llama_mtmd_tts_begin)");
        }
        tts->active = false; // stays so after a failure or an exception
        bool done = false;
        if (const auto s = kggml::llama_mtmd::next(*tts, done); s != KGGML_STATUS_OK) return s;
        tts->active = !done;
        *out_samples = tts->samples.data();
        *out_n = tts->samples.size();
        *out_done = done ? 1 : 0;
        return KGGML_STATUS_OK;
    });
}

KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_tts_request_abort(kggml_llama_mtmd_tts * tts) {
    if (tts != nullptr) kggml_llama_request_abort(tts->context.get());
}

KGGML_LLAMA_MTMD_API void kggml_llama_mtmd_tts_clear_abort(kggml_llama_mtmd_tts * tts) {
    if (tts != nullptr) kggml_llama_clear_abort(tts->context.get());
}

} // extern "C"
