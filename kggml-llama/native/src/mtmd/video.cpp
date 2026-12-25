// video.cpp - video input of the multimodal add-on (KGGML_LLAMA_MEDIA_VIDEO_RGB, #420): the caller's RGB frames as an
// application decoder of libmtmd's video helper, which then samples, scales, timestamps and merges them as the loaded
// model expects. Nothing is decoded and no codec is linked; the frames are read from the caller's memory.
#include "media.hpp"

#include "guard.hpp"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace kggml::llama_mtmd {
namespace {

constexpr uint32_t kChannels = 3;

/// For every output position of one axis: the first input position it reads and its weights (which sum to 1).
struct AxisWeights {
    size_t taps = 0; // weights per output position
    std::vector<uint32_t> first;
    std::vector<float> weights; // [out][taps]
};

/// Bicubic interpolation (a = -0.5) with the kernel widened by the scale when shrinking, so no input pixel is skipped.
AxisWeights bicubic_axis(uint32_t in, uint32_t out) {
    const auto cubic = [](double x) {
        x = std::fabs(x);
        if (x < 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
        if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
        return 0.0;
    };
    const double scale = static_cast<double>(in) / out;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    AxisWeights axis;
    axis.taps = std::min<size_t>(in, static_cast<size_t>(std::ceil(support)) * 2 + 1);
    axis.first.resize(out);
    axis.weights.assign(static_cast<size_t>(out) * axis.taps, 0.0f);
    std::vector<double> w(axis.taps);
    for (uint32_t i = 0; i < out; ++i) {
        const double center = (i + 0.5) * scale;
        const auto last_first = static_cast<int64_t>(in - axis.taps);
        const int64_t first =
            std::clamp<int64_t>(static_cast<int64_t>(std::floor(center - support)), int64_t{0}, last_first);
        double sum = 0.0;
        for (size_t t = 0; t < axis.taps; ++t) {
            w[t] = cubic((static_cast<double>(first) + static_cast<double>(t) + 0.5 - center) / filter_scale);
            sum += w[t];
        }
        axis.first[i] = static_cast<uint32_t>(first);
        for (size_t t = 0; t < axis.taps; ++t) axis.weights[i * axis.taps + t] = static_cast<float>(w[t] / sum);
    }
    return axis;
}

/// Decoder state: the caller's frames and, when the model wants another frame size, the scaler to it.
struct Frames {
    kggml_llama_media media{};
    const kggml_llama_video * video = nullptr;
    int32_t next = 0;
    AxisWeights horizontal; // empty when the frames already have the wanted size
    AxisWeights vertical;
    std::vector<float> rows; // [in height][out width][3]

    void scale(const uint8_t * in, unsigned char * out, uint32_t out_width, uint32_t out_height) {
        const size_t in_width = media.width;
        const size_t in_height = media.height;
        const size_t row = static_cast<size_t>(out_width) * kChannels;
        for (size_t y = 0; y < in_height; ++y) {
            const uint8_t * src = in + y * in_width * kChannels;
            float * dst = rows.data() + y * row;
            for (size_t x = 0; x < out_width; ++x) {
                const float * w = horizontal.weights.data() + x * horizontal.taps;
                const uint8_t * px = src + static_cast<size_t>(horizontal.first[x]) * kChannels;
                std::array<float, kChannels> sum{};
                for (size_t t = 0; t < horizontal.taps; ++t) {
                    for (size_t c = 0; c < kChannels; ++c) sum[c] += w[t] * static_cast<float>(px[t * kChannels + c]);
                }
                std::copy_n(sum.data(), kChannels, dst + x * kChannels);
            }
        }
        for (size_t y = 0; y < out_height; ++y) {
            const float * w = vertical.weights.data() + y * vertical.taps;
            const float * src = rows.data() + static_cast<size_t>(vertical.first[y]) * row;
            for (size_t x = 0; x < row; ++x) {
                float sum = 0.0f;
                for (size_t t = 0; t < vertical.taps; ++t) sum += w[t] * src[t * row + x];
                out[y * row + x] = static_cast<unsigned char>(std::clamp(std::lround(sum), 0L, 255L));
            }
        }
    }
};

// mtmd_helper_video_decoder over the item passed as `user_data` (no path, no buffer).

void * open_frames(void * user_data, const char * /*path*/, const unsigned char * /*buf*/, size_t /*len*/,
                   mtmd_helper_video_stream_info * info) {
    auto frames = std::make_unique<Frames>();
    frames->media = *static_cast<const kggml_llama_media *>(user_data);
    frames->video = static_cast<const kggml_llama_video *>(frames->media.data);
    info->width = frames->media.width;
    info->height = frames->media.height;
    info->fps = frames->video->fps;
    info->n_frames = frames->video->n_frames;
    info->duration = static_cast<float>(frames->video->n_frames) / frames->video->fps;
    return frames.release();
}

bool start_frames(void * state, uint32_t width, uint32_t height, float /*fps*/, bool * /*fps_picked*/) {
    auto & f = *static_cast<Frames *>(state);
    if (width == 0 || height == 0) return false;
    if (width != f.media.width || height != f.media.height) {
        f.horizontal = bicubic_axis(f.media.width, width);
        f.vertical = bicubic_axis(f.media.height, height);
        f.rows.resize(static_cast<size_t>(f.media.height) * width * kChannels);
    }
    return true;
}

bool read_frame(void * state, unsigned char * rgb, uint32_t width, uint32_t height) {
    auto & f = *static_cast<Frames *>(state);
    if (f.next >= f.video->n_frames) return false;
    const uint8_t * frame = f.video->frames[f.next++];
    if (rgb == nullptr) return true; // skipped by the model's sampling
    if (f.rows.empty()) {
        std::memcpy(rgb, frame, f.video->frame_size);
    } else {
        f.scale(frame, rgb, width, height);
    }
    return true;
}

void close_frames(void * state) {
    delete static_cast<Frames *>(state);
}

int next_part(size_t /*index*/, void * user_data, mtmd_bitmap ** out_bitmap, char ** out_text) {
    return mtmd_helper_video_read_next(static_cast<mtmd_helper_video *>(user_data), out_bitmap, out_text);
}

/// The most frames the loaded model takes from any video: what it samples from a very long one (0 = no limit of its
/// own).
int32_t frame_cap(const mtmd_context * ctx, const kggml_llama_media & m) {
    constexpr int32_t kLongVideoFrames = 1'000'000; // at 1 fps
    const mtmd_video_config config = mtmd_get_video_config(ctx, static_cast<int32_t>(m.width),
                                                           static_cast<int32_t>(m.height), kLongVideoFrames, 1.0f);
    return config.n_frames > 0 ? std::min(config.n_frames, KGGML_LLAMA_MAX_VIDEO_FRAMES) : KGGML_LLAMA_MAX_VIDEO_FRAMES;
}

} // namespace

kggml_status make_video_bitmap(const mtmd_context * ctx, const kggml_llama_media & m, const std::string & where,
                               MediaBitmap & out) {
    const auto reject = [&](const std::string & what) {
        return fail(KGGML_STATUS_INVALID_ARGUMENT, (where + what).c_str());
    };
    if (m.size != sizeof(kggml_llama_video)) return reject("size is not sizeof(kggml_llama_video)");
    const auto & video = *static_cast<const kggml_llama_video *>(m.data);
    if (video.n_frames < 1 || video.frames == nullptr) return reject("the video has no frames");
    if (std::isnan(video.fps) || video.fps < KGGML_LLAMA_MIN_VIDEO_FPS || video.fps > KGGML_LLAMA_MAX_VIDEO_FPS) {
        return reject("fps " + std::to_string(video.fps) + " is outside " + std::to_string(KGGML_LLAMA_MIN_VIDEO_FPS) +
                      ".." + std::to_string(KGGML_LLAMA_MAX_VIDEO_FPS));
    }
    if (m.width == 0 || m.height == 0) return reject("width and height must be > 0");
    if (m.width > KGGML_LLAMA_MAX_IMAGE_SIDE || m.height > KGGML_LLAMA_MAX_IMAGE_SIDE) {
        return reject("video frames of " + std::to_string(m.width) + "x" + std::to_string(m.height) +
                      " pixels; at most " + std::to_string(KGGML_LLAMA_MAX_IMAGE_SIDE) + " per side are taken");
    }
    const uint64_t expected = static_cast<uint64_t>(m.width) * m.height * kChannels;
    if (expected != video.frame_size) {
        return reject("RGB frame size " + std::to_string(video.frame_size) +
                      " != width * height * 3 = " + std::to_string(expected));
    }
    if (const int32_t cap = frame_cap(ctx, m); video.n_frames > cap) {
        return reject("the video has " + std::to_string(video.n_frames) + " frames; this model takes at most " +
                      std::to_string(cap) + " (sample fewer frames per second, or pass a shorter part)");
    }
    for (int32_t i = 0; i < video.n_frames; ++i) {
        if (video.frames[i] == nullptr) return reject("frame " + std::to_string(i) + " is NULL");
    }

    kggml_llama_media item = m; // copied again by open_frames(), which runs inside mtmd_helper_video_init()
    mtmd_helper_video_decoder decoder{};
    decoder.open = open_frames;
    decoder.start = start_frames;
    decoder.read_frame = read_frame;
    decoder.close = close_frames;
    decoder.user_data = &item;
    mtmd_helper_video_init_params params = mtmd_helper_video_init_params_default();
    params.fps_target = 0.0f; // a model without a sampling rate of its own gets every frame
    params.no_soundtrack = true;
    params.decoder = &decoder; // copied by the helper
    out.video.reset(mtmd_helper_video_init(ctx, nullptr, params));
    if (!out.video) return fail(KGGML_STATUS_NATIVE_FAILURE, (where + "libmtmd could not read the video").c_str());
    out.bitmap.reset(mtmd_bitmap_init_lazy(ctx, "", out.video.get(), next_part));
    if (!out.bitmap) return fail(KGGML_STATUS_NATIVE_FAILURE, (where + "libmtmd could not wrap the video").c_str());
    mtmd_bitmap_set_is_video(out.bitmap.get(), true);
    return KGGML_STATUS_OK;
}

} // namespace kggml::llama_mtmd
