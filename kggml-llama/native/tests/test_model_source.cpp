// GGUF models loaded from a descriptor range and from memory (#418): the same model as from its path, the mapping
// decision, range / truncation errors, and what a load does to the caller's descriptor.
#include "fixtures.hpp"

#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#    include <fcntl.h>
#    include <unistd.h>
#endif

using namespace kggml::test;

namespace {

std::vector<char> read_all(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

const std::vector<char> & model_bytes() {
    static const std::vector<char> bytes = read_all(tiny_model_path());
    return bytes;
}

std::vector<float> logits_of(kggml_llama_model * model) {
    auto context = make_context(model, small_context_params());
    if (!context) return {};
    const auto prompt = letter_prompt(12);
    EXPECT_EQ(kggml_llama_decode(context.get(), prompt.data(), static_cast<int32_t>(prompt.size()), 0, 0, 1),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    return last_logits(context.get());
}

const std::vector<float> & path_logits() {
    static const std::vector<float> logits = logits_of(load_tiny_model().get());
    return logits;
}

kggml_llama_model_params params_with(int32_t use_mmap, int32_t use_mlock = 0) {
    kggml_llama_model_params p{};
    EXPECT_EQ(kggml_llama_model_default_params(&p), KGGML_STATUS_OK);
    p.use_mmap = use_mmap;
    p.use_mlock = use_mlock;
    return p;
}

kggml_status buffer_status(const void * data, size_t size) {
    kggml_llama_model * m = nullptr;
    const kggml_status s = kggml_llama_model_load_from_buffer(data, size, nullptr, &m);
    EXPECT_EQ(m == nullptr, s != KGGML_STATUS_OK);
    kggml_llama_model_free(m);
    return s;
}

void expect_error_contains(const std::string & text) {
    EXPECT_NE(std::string(kggml_llama_last_error()).find(text), std::string::npos) << kggml_llama_last_error();
}

} // namespace

TEST(LlamaModelSource, ABufferLoadsTheSameModelAsItsFile) {
    const int32_t refs = kggml_runtime_ref_count();
    std::vector<char> copy = model_bytes();
    kggml_llama_model * raw = nullptr;
    ASSERT_EQ(kggml_llama_model_load_from_buffer(copy.data(), copy.size(), nullptr, &raw), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    ModelPtr model(raw);
    copy.assign(copy.size(), 0); // the model no longer needs it
    copy.clear();
    copy.shrink_to_fit();
    EXPECT_EQ(logits_of(model.get()), path_logits());
    model.reset();
    EXPECT_EQ(kggml_runtime_ref_count(), refs);
}

TEST(LlamaModelSource, BadBuffersAreTypedErrors) {
    const auto & bytes = model_bytes();
    EXPECT_EQ(buffer_status(nullptr, 10), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(buffer_status(bytes.data(), 0), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_model_load_from_buffer(bytes.data(), bytes.size(), nullptr, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    const std::string garbage(4096, 'x');
    EXPECT_EQ(buffer_status(garbage.data(), garbage.size()), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("not a loadable GGUF");
    EXPECT_EQ(buffer_status(bytes.data(), 100), KGGML_STATUS_MODEL_LOAD_FAILED);
    EXPECT_EQ(buffer_status(bytes.data(), bytes.size() - 64), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("truncated");
}

TEST(LlamaModelSource, OneFileOfASplitModelNeedsAPath) {
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_u16(gguf, "split.count", 2);
    const std::string path = ::testing::TempDir() + "kggml-llama-split.gguf";
    ASSERT_TRUE(gguf_write_to_file(gguf, path.c_str(), /*only_meta=*/true));
    gguf_free(gguf);
    const std::vector<char> bytes = read_all(path);
    EXPECT_EQ(buffer_status(bytes.data(), bytes.size()), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("split GGUF");
    EXPECT_EQ(std::remove(path.c_str()), 0);
}

TEST(LlamaModelSource, TheProgressCallbackCancelsABufferLoad) {
    kggml_llama_model_params p = params_with(0);
    p.progress_callback = [](float, void *) -> int32_t { return 0; };
    kggml_llama_model * m = nullptr;
    EXPECT_EQ(kggml_llama_model_load_from_buffer(model_bytes().data(), model_bytes().size(), &p, &m),
              KGGML_STATUS_CANCELLED);
    EXPECT_EQ(m, nullptr);
}

#if defined(_WIN32)

TEST(LlamaModelSource, DescriptorsAreRejectedOnWindows) {
    kggml_llama_model * m = nullptr;
    EXPECT_EQ(kggml_llama_model_load_from_fd(0, 0, -1, nullptr, &m), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(m, nullptr);
}

#else

namespace {

/// A file with the tiny model at `offset`, between bytes that are not part of it, and a descriptor open on it.
class Container {
public:
    explicit Container(size_t offset, size_t trailing = 5000)
        : path_(::testing::TempDir() + "kggml-llama-container-" + std::to_string(::getpid()) + "-" +
                std::to_string(offset) + ".bin") {
        std::ofstream out(path_, std::ios::binary);
        out << std::string(offset, 'a');
        out.write(model_bytes().data(), static_cast<std::streamsize>(model_bytes().size()));
        out << std::string(trailing, 'z');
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
    [[nodiscard]] const std::string & path() const { return path_; }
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

ModelPtr load_fd(int fd, int64_t offset, int64_t length, const kggml_llama_model_params & p) {
    kggml_llama_model * m = nullptr;
    EXPECT_EQ(kggml_llama_model_load_from_fd(fd, offset, length, &p, &m), KGGML_STATUS_OK) << kggml_llama_last_error();
    return ModelPtr(m);
}

kggml_status fd_status(int fd, int64_t offset, int64_t length) {
    kggml_llama_model * m = nullptr;
    const kggml_status s = kggml_llama_model_load_from_fd(fd, offset, length, nullptr, &m);
    EXPECT_EQ(m == nullptr, s != KGGML_STATUS_OK);
    kggml_llama_model_free(m);
    return s;
}

} // namespace

TEST(LlamaModelSource, AnAlignedRangeIsMappedAndOutlivesTheDescriptor) {
    Container file(4096 + 32);
    ASSERT_EQ(::lseek(file.fd(), 17, SEEK_SET), 17);
    auto model = load_fd(file.fd(), 4096 + 32, model_size(), params_with(1));
    ASSERT_TRUE(model);
#    if defined(KGGML_LLAMA_TEST_HOOKS)
    EXPECT_EQ(kggml_llama_test_last_load_mapped(), 1);
#    endif
    EXPECT_EQ(::lseek(file.fd(), 0, SEEK_CUR), 17) << "the caller's file offset moved";
    file.close_fd();
    EXPECT_EQ(logits_of(model.get()), path_logits());
}

TEST(LlamaModelSource, AnUnalignedRangeIsReadIntoMemory) {
    Container file(4100); // zipalign's 4 bytes, as for an asset of an APK
    ASSERT_EQ(::lseek(file.fd(), 17, SEEK_SET), 17);
    auto model = load_fd(file.fd(), 4100, model_size(), params_with(1));
    ASSERT_TRUE(model);
#    if defined(KGGML_LLAMA_TEST_HOOKS)
    EXPECT_EQ(kggml_llama_test_last_load_mapped(), 0);
#    endif
    EXPECT_EQ(::lseek(file.fd(), 0, SEEK_CUR), 17) << "the caller's file offset moved";
    file.close_fd();
    EXPECT_EQ(logits_of(model.get()), path_logits());
}

TEST(LlamaModelSource, MmapOffAndMlockAtAnOffsetReadIntoMemory) {
    Container file(64);
    for (const auto & p : {params_with(0), params_with(1, 1)}) {
        auto model = load_fd(file.fd(), 64, model_size(), p);
        ASSERT_TRUE(model);
#    if defined(KGGML_LLAMA_TEST_HOOKS)
        EXPECT_EQ(kggml_llama_test_last_load_mapped(), 0);
#    endif
        EXPECT_EQ(logits_of(model.get()), path_logits());
    }
}

TEST(LlamaModelSource, ALengthOfMinusOneReadsToTheEndOfTheFile) {
    Container file(32, 0);
    auto model = load_fd(file.fd(), 32, -1, params_with(1));
    ASSERT_TRUE(model);
    EXPECT_EQ(logits_of(model.get()), path_logits());
}

#    if defined(KGGML_LLAMA_TEST_HOOKS)
TEST(LlamaModelSource, AFileThatCannotBeOpenedAgainIsMappedThroughTheSharedOffset) {
    struct NoReopen {
        NoReopen() { kggml_llama_test_fd_no_reopen(1); }
        ~NoReopen() { kggml_llama_test_fd_no_reopen(0); }
        NoReopen(const NoReopen &) = delete;
        NoReopen & operator=(const NoReopen &) = delete;
        NoReopen(NoReopen &&) = delete;
        NoReopen & operator=(NoReopen &&) = delete;
    };
    const NoReopen scope;
    Container file(64);
    ASSERT_EQ(::lseek(file.fd(), 17, SEEK_SET), 17);
    auto model = load_fd(file.fd(), 64, model_size(), params_with(1));
    ASSERT_TRUE(model);
    EXPECT_EQ(kggml_llama_test_last_load_mapped(), 1);
    EXPECT_EQ(::lseek(file.fd(), 0, SEEK_CUR), 17) << "the caller's file offset was not put back";
    EXPECT_EQ(logits_of(model.get()), path_logits());

    // Loads of one descriptor take turns.
    std::vector<ModelPtr> models(4);
    std::vector<std::thread> threads;
    threads.reserve(models.size());
    for (auto & slot : models) {
        threads.emplace_back([&slot, &file] { slot = load_fd(file.fd(), 64, model_size(), params_with(1)); });
    }
    for (auto & t : threads) t.join();
    for (const auto & m : models) {
        ASSERT_TRUE(m);
        EXPECT_EQ(logits_of(m.get()), path_logits());
    }
    EXPECT_EQ(::lseek(file.fd(), 0, SEEK_CUR), 17);
}
#    endif

TEST(LlamaModelSource, OneDescriptorServesSeveralLoadsAtOnce) {
    Container file(4100);
    std::vector<ModelPtr> models(4);
    std::vector<std::thread> threads;
    threads.reserve(models.size());
    for (size_t i = 0; i < models.size(); ++i) {
        threads.emplace_back(
            [&, i] { models[i] = load_fd(file.fd(), 4100, model_size(), params_with(static_cast<int32_t>(i % 2))); });
    }
    for (auto & t : threads) t.join();
    for (const auto & m : models) {
        ASSERT_TRUE(m);
        EXPECT_EQ(logits_of(m.get()), path_logits());
    }
}

TEST(LlamaModelSource, BadRangesAreInvalidArguments) {
    const Container file(64);
    EXPECT_EQ(fd_status(-1, 0, -1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(fd_status(file.fd(), -1, -1), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(fd_status(file.fd(), 0, 0), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(fd_status(file.fd(), 0, -2), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(LlamaModelSource, UnreadableSourcesAreLoadFailures) {
    const int32_t refs = kggml_runtime_ref_count();
    Container file(64, 0);
    EXPECT_EQ(fd_status(file.fd(), 64, model_size() + 1), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("truncated");
    EXPECT_EQ(fd_status(file.fd(), 64 + model_size(), -1), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("truncated");
    EXPECT_EQ(fd_status(file.fd(), std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max()),
              KGGML_STATUS_MODEL_LOAD_FAILED);
    // The file has the bytes, but the range ends inside the last tensor.
    EXPECT_EQ(fd_status(file.fd(), 64, model_size() - 64), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("truncated");
    EXPECT_EQ(fd_status(file.fd(), 60, -1), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("not a loadable GGUF");

    int ends[2] = {-1, -1};
    ASSERT_EQ(::pipe(ends), 0);
    EXPECT_EQ(fd_status(ends[0], 0, -1), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("not a regular file");
    EXPECT_EQ(::close(ends[0]), 0);
    EXPECT_EQ(::close(ends[1]), 0);

    const int write_only = ::open(file.path().c_str(), O_WRONLY | O_CLOEXEC);
    ASSERT_GE(write_only, 0);
    EXPECT_EQ(fd_status(write_only, 64, -1), KGGML_STATUS_MODEL_LOAD_FAILED);
    expect_error_contains("not open for reading");
    EXPECT_EQ(::close(write_only), 0);

    EXPECT_EQ(fd_status(1 << 20, 0, -1), KGGML_STATUS_MODEL_LOAD_FAILED) << "a descriptor that is not open";
    EXPECT_EQ(kggml_runtime_ref_count(), refs);
}

#endif // !_WIN32
