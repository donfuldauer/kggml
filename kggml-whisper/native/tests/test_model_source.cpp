// Whisper models loaded from a descriptor range and from memory (#418): the same transcription as from the path,
// range / truncation errors, and what a load does to the caller's descriptor.
#include "ggml.h"
#include "kggml_whisper.h"
#include "tiny_model.hpp"

#include <algorithm>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#    include <fcntl.h>
#    include <unistd.h>
#endif

using namespace kggml::test;

namespace {

struct ContextDeleter {
    void operator()(kggml_whisper_context * c) const noexcept { kggml_whisper_free(c); }
};
using ContextPtr = std::unique_ptr<kggml_whisper_context, ContextDeleter>;

const std::vector<char> & model_bytes() {
    static const std::vector<char> bytes = [] {
        std::ifstream in(tiny_model_path(), std::ios::binary);
        return std::vector<char>{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }();
    return bytes;
}

/// The segments of a fixed clip, with their times.
std::string transcribe(kggml_whisper_context * context) {
    std::vector<float> pcm(16000);
    for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = 0.2f * std::sin(static_cast<float>(i) * 0.05f);
    kggml_whisper_transcribe_params p{};
    EXPECT_EQ(kggml_whisper_transcribe_default_params(&p), KGGML_STATUS_OK);
    p.n_threads = 2;
    p.max_tokens = 8;
    p.temperature_inc = 0.0f;
    EXPECT_EQ(kggml_whisper_transcribe(context, pcm.data(), pcm.size(), &p), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    int32_t count = 0;
    EXPECT_EQ(kggml_whisper_segment_count(context, &count), KGGML_STATUS_OK);
    EXPECT_GT(count, 0) << "nothing to compare";
    std::string text = std::to_string(count);
    for (int32_t i = 0; i < count; ++i) {
        kggml_whisper_segment segment{};
        EXPECT_EQ(kggml_whisper_get_segment(context, i, &segment), KGGML_STATUS_OK);
        text += "|" + std::to_string(segment.t0_ms) + "-" + std::to_string(segment.t1_ms) + ":" + segment.text;
    }
    return text;
}

const std::string & path_text() {
    static const std::string text = [] {
        kggml_whisper_context * raw = nullptr;
        EXPECT_EQ(kggml_whisper_init_from_file(tiny_model_path().c_str(), nullptr, &raw), KGGML_STATUS_OK);
        const ContextPtr context(raw);
        return transcribe(raw);
    }();
    return text;
}

kggml_status buffer_status(const void * data, size_t size, int32_t heads = KGGML_WHISPER_AHEADS_NONE) {
    kggml_whisper_context_params p{};
    EXPECT_EQ(kggml_whisper_context_default_params(&p), KGGML_STATUS_OK);
    p.alignment_heads = heads;
    kggml_whisper_context * c = nullptr;
    const kggml_status s = kggml_whisper_init_from_buffer(data, size, &p, &c);
    EXPECT_EQ(c == nullptr, s != KGGML_STATUS_OK);
    kggml_whisper_free(c);
    return s;
}

void expect_error_contains(const std::string & text) {
    EXPECT_NE(std::string(kggml_whisper_last_error()).find(text), std::string::npos) << kggml_whisper_last_error();
}

} // namespace

TEST(WhisperModelSource, ABufferLoadsTheSameModelAsItsFile) {
    const int32_t refs = kggml_runtime_ref_count();
    std::vector<char> copy = model_bytes();
    kggml_whisper_context * raw = nullptr;
    ASSERT_EQ(kggml_whisper_init_from_buffer(copy.data(), copy.size(), nullptr, &raw), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    ContextPtr context(raw);
    copy.assign(copy.size(), 0); // the context no longer needs it
    EXPECT_EQ(transcribe(context.get()), path_text());
    context.reset();
    EXPECT_EQ(kggml_runtime_ref_count(), refs);
}

TEST(WhisperModelSource, BadBuffersAreTypedErrors) {
    const auto & bytes = model_bytes();
    EXPECT_EQ(buffer_status(nullptr, 10), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(buffer_status(bytes.data(), 0), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_init_from_buffer(bytes.data(), bytes.size(), nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    const std::string garbage(4096, 'x');
    EXPECT_EQ(buffer_status(garbage.data(), garbage.size()), KGGML_STATUS_MODEL_LOAD_FAILED);
}

TEST(WhisperModelSource, ATruncatedModelIsRejectedWhereverItEnds) {
    const auto & bytes = model_bytes();
    // Inside the last tensor (whisper.cpp itself would load it with the rest missing), in the middle, in the header.
    for (const size_t cut : {size_t{1}, size_t{4}, size_t{12}, size_t{100}, bytes.size() / 2, bytes.size() - 30}) {
        EXPECT_EQ(buffer_status(bytes.data(), bytes.size() - cut), KGGML_STATUS_MODEL_LOAD_FAILED) << cut;
    }
    EXPECT_EQ(buffer_status(bytes.data(), bytes.size() - 1), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("truncated");
}

TEST(WhisperModelSource, AModelWithoutTensorsIsTruncated) {
    const auto & bytes = model_bytes();
    const std::string first = "encoder.positional_embedding";
    const auto name = std::search(bytes.begin(), bytes.end(), first.begin(), first.end());
    ASSERT_NE(name, bytes.end());
    // Before the name: n_dims, the name's length, the type and two dimensions.
    const size_t end = static_cast<size_t>(name - bytes.begin()) - 5 * sizeof(int32_t);
    EXPECT_EQ(buffer_status(bytes.data(), end), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("truncated");
}

TEST(WhisperModelSource, AlignmentHeadsAreReadFromTheSource) {
    const auto & bytes = model_bytes();
    EXPECT_EQ(buffer_status(bytes.data(), bytes.size(), KGGML_WHISPER_AHEADS_AUTO), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    EXPECT_EQ(buffer_status(bytes.data(), bytes.size(), KGGML_WHISPER_AHEADS_LARGE_V3), KGGML_STATUS_INVALID_ARGUMENT);
    expect_error_contains("large-v3");
    EXPECT_EQ(buffer_status(bytes.data(), 20, KGGML_WHISPER_AHEADS_AUTO), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("bad or short header");
}

#if defined(_WIN32)

TEST(WhisperModelSource, DescriptorsAreRejectedOnWindows) {
    kggml_whisper_context * c = nullptr;
    EXPECT_EQ(kggml_whisper_init_from_fd(0, 0, -1, nullptr, &c), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(c, nullptr);
    int32_t copy = 0;
    EXPECT_EQ(kggml_whisper_dup_fd(0, &copy), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(copy, -1);
}

#else

namespace {

/// A file with the tiny model at `kOffset`, between bytes that are not part of it, and a descriptor open on it.
class Container {
public:
    static constexpr int64_t kOffset = 4101;

    Container() : path_(::testing::TempDir() + "kggml-whisper-container-" + std::to_string(::getpid()) + ".bin") {
        std::ofstream out(path_, std::ios::binary);
        out << std::string(static_cast<size_t>(kOffset), 'a');
        out.write(model_bytes().data(), static_cast<std::streamsize>(model_bytes().size()));
        out << std::string(5000, 'z');
        out.close();
        EXPECT_TRUE(out.good());
        fd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        EXPECT_GE(fd_, 0);
    }
    ~Container() {
        close_fd();
        static_cast<void>(std::remove(path_.c_str()));
    }
    Container(const Container &) = delete;
    Container & operator=(const Container &) = delete;
    Container(Container &&) = delete;
    Container & operator=(Container &&) = delete;

    [[nodiscard]] int fd() const { return fd_; }
    void close_fd() {
        if (fd_ >= 0) static_cast<void>(::close(fd_));
        fd_ = -1;
    }

private:
    std::string path_;
    int fd_ = -1;
};

int64_t model_size() {
    return static_cast<int64_t>(model_bytes().size());
}

ContextPtr init_fd(int fd, int64_t offset, int64_t length) {
    kggml_whisper_context * c = nullptr;
    EXPECT_EQ(kggml_whisper_init_from_fd(fd, offset, length, nullptr, &c), KGGML_STATUS_OK)
        << kggml_whisper_last_error();
    return ContextPtr(c);
}

kggml_status fd_status(int fd, int64_t offset, int64_t length) {
    kggml_whisper_context * c = nullptr;
    const kggml_status s = kggml_whisper_init_from_fd(fd, offset, length, nullptr, &c);
    EXPECT_EQ(c == nullptr, s != KGGML_STATUS_OK);
    kggml_whisper_free(c);
    return s;
}

} // namespace

TEST(WhisperModelSource, ARangeOfADescriptorLoadsTheSameModel) {
    Container file;
    ASSERT_EQ(::lseek(file.fd(), 17, SEEK_SET), 17);
    const auto context = init_fd(file.fd(), Container::kOffset, model_size());
    ASSERT_TRUE(context);
    EXPECT_EQ(::lseek(file.fd(), 0, SEEK_CUR), 17) << "the caller's file offset moved";
    file.close_fd();
    EXPECT_EQ(transcribe(context.get()), path_text());
}

TEST(WhisperModelSource, OneDescriptorServesSeveralLoadsAtOnce) {
    const Container file;
    std::vector<ContextPtr> contexts(4);
    std::vector<std::thread> threads;
    threads.reserve(contexts.size());
    for (auto & slot : contexts) {
        threads.emplace_back([&] { slot = init_fd(file.fd(), Container::kOffset, model_size()); });
    }
    for (auto & t : threads) t.join();
    for (const auto & c : contexts) {
        ASSERT_TRUE(c);
        EXPECT_EQ(transcribe(c.get()), path_text());
    }
}

// #578: ggml's logger is process-wide and unsynchronized, so a load must not write it once the log filter is in.
TEST(WhisperModelSource, ALoadLeavesTheLoggerOfTheProcessAlone) {
    const Container file;
    ASSERT_TRUE(init_fd(file.fd(), Container::kOffset, model_size())); // installs the log filter
    ggml_log_callback saved = nullptr;
    void * saved_data = nullptr;
    ggml_log_get(&saved, &saved_data);
    const ggml_log_callback other = [](ggml_log_level, const char *, void *) {};
    int marker = 0;
    ggml_log_set(other, &marker);
    const bool loaded = init_fd(file.fd(), Container::kOffset, model_size()) != nullptr;
    ggml_log_callback current = nullptr;
    void * current_data = nullptr;
    ggml_log_get(&current, &current_data);
    ggml_log_set(saved, saved_data);
    EXPECT_TRUE(loaded);
    EXPECT_EQ(current, other);
    EXPECT_EQ(current_data, &marker);
}

TEST(WhisperModelSource, ADuplicateOutlivesTheOriginalDescriptor) {
    Container file;
    int32_t copy = -1;
    ASSERT_EQ(kggml_whisper_dup_fd(file.fd(), &copy), KGGML_STATUS_OK) << kggml_whisper_last_error();
    ASSERT_GE(copy, 0);
    EXPECT_NE(copy, file.fd());
    file.close_fd();
    EXPECT_TRUE(init_fd(copy, Container::kOffset, model_size()));
    kggml_whisper_close_fd(copy);
    EXPECT_EQ(::fcntl(copy, F_GETFD), -1) << "still open";
    kggml_whisper_close_fd(-1);

    EXPECT_EQ(kggml_whisper_dup_fd(-1, &copy), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_whisper_dup_fd(1 << 20, &copy), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(copy, -1);
    EXPECT_EQ(kggml_whisper_dup_fd(0, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(WhisperModelSource, BadRangesAndUnreadableDescriptorsAreTypedErrors) {
    const int32_t refs = kggml_runtime_ref_count();
    const Container file;
    EXPECT_EQ(fd_status(-1, 0, -1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(fd_status(file.fd(), -1, -1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(fd_status(file.fd(), 0, 0), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(fd_status(file.fd(), 0, -2), KGGML_STATUS_INVALID_ARGUMENT);

    EXPECT_EQ(fd_status(file.fd(), Container::kOffset, model_size() + 5001), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("truncated");
    EXPECT_EQ(fd_status(file.fd(), Container::kOffset, model_size() - 1), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("truncated");
    EXPECT_EQ(fd_status(file.fd(), std::numeric_limits<int64_t>::max(), -1), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(fd_status(file.fd(), Container::kOffset + 1, -1), KGGML_STATUS_MODEL_LOAD_FAILED);

    int ends[2] = {-1, -1};
    ASSERT_EQ(::pipe(ends), 0);
    EXPECT_EQ(fd_status(ends[0], 0, -1), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("not a regular file");
    EXPECT_EQ(::close(ends[0]), 0);
    EXPECT_EQ(::close(ends[1]), 0);
    EXPECT_EQ(kggml_runtime_ref_count(), refs);
}

#endif // !_WIN32
