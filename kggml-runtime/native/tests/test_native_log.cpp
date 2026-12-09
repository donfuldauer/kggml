// ggml log / native stderr line routing (native_log.hpp, issue #220).
#include "native_log.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#    include <fcntl.h>
#    include <unistd.h>

#    include <cstdio>
#endif

using kggml::runtime::ggml_line_logger;
using kggml::runtime::line_splitter;
using kggml::runtime::log_priority;
using kggml::runtime::priority_for;

namespace {

using entry = std::pair<log_priority, std::string>;

struct recorder {
    std::vector<entry> lines;
    line_splitter::sink sink() {
        return [this](log_priority p, std::string_view line) { lines.emplace_back(p, std::string(line)); };
    }
};

} // namespace

TEST(NativeLogTest, LevelMapping) {
    EXPECT_EQ(priority_for(GGML_LOG_LEVEL_DEBUG, log_priority::error), log_priority::debug);
    EXPECT_EQ(priority_for(GGML_LOG_LEVEL_INFO, log_priority::error), log_priority::info);
    EXPECT_EQ(priority_for(GGML_LOG_LEVEL_WARN, log_priority::info), log_priority::warn);
    EXPECT_EQ(priority_for(GGML_LOG_LEVEL_ERROR, log_priority::info), log_priority::error);
    EXPECT_EQ(priority_for(GGML_LOG_LEVEL_NONE, log_priority::error), log_priority::info);
    EXPECT_EQ(priority_for(static_cast<ggml_log_level>(99), log_priority::error), log_priority::info);
}

TEST(NativeLogTest, ContinuationKeepsThePreviousPriority) {
    EXPECT_EQ(priority_for(GGML_LOG_LEVEL_CONT, log_priority::warn), log_priority::warn);
    EXPECT_EQ(priority_for(GGML_LOG_LEVEL_CONT, log_priority::error), log_priority::error);
}

TEST(NativeLogTest, SplitsCompleteLines) {
    recorder r;
    line_splitter s(100, r.sink());
    s.write(log_priority::info, "one\ntwo\n");
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::info, "one"}, {log_priority::info, "two"}}));
}

TEST(NativeLogTest, JoinsPartialLines) {
    recorder r;
    line_splitter s(100, r.sink());
    s.write(log_priority::warn, "compute pipeline ");
    s.write(log_priority::info, "creation failed");
    EXPECT_TRUE(r.lines.empty());
    s.write(log_priority::info, " for x\nnext");
    // The partial line keeps the priority of the fragment that started it.
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::warn, "compute pipeline creation failed for x"}}));
    s.flush();
    EXPECT_EQ(r.lines.back(), (entry{log_priority::info, "next"}));
}

TEST(NativeLogTest, DropsEmptyLinesAndCarriageReturns) {
    recorder r;
    line_splitter s(100, r.sink());
    s.write(log_priority::info, "\n\nline\r\n\r\n");
    s.flush();
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::info, "line"}}));
}

TEST(NativeLogTest, FlushWithoutTrailingNewline) {
    recorder r;
    line_splitter s(100, r.sink());
    s.write(log_priority::error, "no newline");
    EXPECT_TRUE(r.lines.empty());
    s.flush();
    s.flush(); // nothing pending: emits nothing
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::error, "no newline"}}));
}

TEST(NativeLogTest, SplitsOverlongLinesIntoChunks) {
    recorder r;
    line_splitter s(4, r.sink());
    s.write(log_priority::info, "abcdefghij\nxy\n");
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::info, "abcd"},
                                           {log_priority::info, "efgh"},
                                           {log_priority::info, "ij"},
                                           {log_priority::info, "xy"}}));
}

TEST(NativeLogTest, OverlongPartialLineIsEmittedBeforeItsNewline) {
    recorder r;
    line_splitter s(4, r.sink());
    for (int i = 0; i < 3; ++i) s.write(log_priority::info, "abc"); // 9 bytes, no newline: memory stays bounded
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::info, "abca"}, {log_priority::info, "bcab"}}));
    s.write(log_priority::info, "\n");
    EXPECT_EQ(r.lines.back(), (entry{log_priority::info, "c"}));
}

TEST(NativeLogTest, ChunksNeverSplitUtf8Characters) {
    recorder r;
    line_splitter s(4, r.sink());
    s.write(log_priority::info, "ab\xC3\xA9\xE2\x82\xAC\n"); // "abé€": a 4-byte cut would split é / €
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::info, "ab\xC3\xA9"}, {log_priority::info, "\xE2\x82\xAC"}}));

    r.lines.clear();
    s.write(log_priority::info, "a\xE2\x82\xAC"
                                "bc\n"); // "a€bc": 4 bytes "a€" fit exactly
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::info, "a\xE2\x82\xAC"}, {log_priority::info, "bc"}}));

    r.lines.clear();
    s.write(log_priority::info, "\x80\x80\x80\x80\x80\x80\n"); // not UTF-8: plain byte chunks
    EXPECT_EQ(r.lines,
              (std::vector<entry>{{log_priority::info, "\x80\x80\x80\x80"}, {log_priority::info, "\x80\x80"}}));
}

TEST(NativeLogTest, GgmlLoggerFollowsContinuations) {
    recorder r;
    ggml_line_logger logger(100, r.sink());
    ggml_line_logger::callback(GGML_LOG_LEVEL_WARN, "ggml_vulkan: Vulkan0 has no ", &logger);
    ggml_line_logger::callback(GGML_LOG_LEVEL_CONT, "vkGetBufferDeviceAddress\n", &logger);
    ggml_line_logger::callback(GGML_LOG_LEVEL_INFO, "loading", &logger);
    ggml_line_logger::callback(GGML_LOG_LEVEL_CONT, ".", &logger);
    ggml_line_logger::callback(GGML_LOG_LEVEL_CONT, ".\n", &logger);
    ggml_line_logger::callback(GGML_LOG_LEVEL_ERROR, nullptr, &logger); // ignored
    ggml_line_logger::callback(GGML_LOG_LEVEL_ERROR, "ignored", nullptr);
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::warn, "ggml_vulkan: Vulkan0 has no vkGetBufferDeviceAddress"},
                                           {log_priority::info, "loading.."}}));
}

TEST(NativeLogTest, GgmlLoggerSwallowsSinkExceptions) {
    ggml_line_logger logger(100, [](log_priority, std::string_view) { throw std::runtime_error("sink failed"); });
    EXPECT_NO_THROW(logger.log(GGML_LOG_LEVEL_INFO, "line\n"));
}

TEST(NativeLogTest, AbortMessageIsFatalAndSplitIntoLines) {
    recorder r;
    kggml::runtime::log_abort_message(
        "/src/ggml-opencl.cpp:10048: GGML_ASSERT(0) failed\r\nsecond line\n\nthird", 100, r.sink());
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::fatal, "/src/ggml-opencl.cpp:10048: GGML_ASSERT(0) failed"},
                                           {log_priority::fatal, "second line"},
                                           {log_priority::fatal, "third"}}));
}

TEST(NativeLogTest, AbortMessageChunksOverlongLines) {
    recorder r;
    kggml::runtime::log_abort_message("abcdefghij", 4, r.sink());
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::fatal, "abcd"},
                                           {log_priority::fatal, "efgh"},
                                           {log_priority::fatal, "ij"}}));
}

TEST(NativeLogTest, AbortMessageWithoutTextStillLogs) {
    recorder r;
    kggml::runtime::log_abort_message(nullptr, 100, r.sink());
    kggml::runtime::log_abort_message("", 100, r.sink());
    kggml::runtime::log_abort_message("\n", 100, r.sink());
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::fatal, "(no message)"},
                                           {log_priority::fatal, "(no message)"},
                                           {log_priority::fatal, "(no message)"}}));
}

TEST(NativeLogTest, AbortMessageSwallowsSinkExceptions) {
    int calls = 0;
    EXPECT_NO_THROW(kggml::runtime::log_abort_message("one\ntwo", 100, [&](log_priority, std::string_view) {
        ++calls;
        throw std::runtime_error("sink failed");
    }));
    EXPECT_EQ(calls, 1);
}

TEST(NativeLogTest, InstallIsSafeAndIdempotent) {
    // A no-op off Android; must never throw or crash, however often it runs.
    kggml::runtime::install_native_logging();
    kggml::runtime::install_native_logging();
}

#if !defined(_WIN32)
TEST(NativeLogTest, ForwardsAPipeUntilEndOfFile) {
    int fds[2] = {-1, -1};
    ASSERT_EQ(pipe(fds), 0);
    const std::string text = "first\nsecond line\nlast without newline";
    ASSERT_EQ(write(fds[1], text.data(), text.size()), static_cast<ssize_t>(text.size()));
    close(fds[1]);
    recorder r;
    kggml::runtime::forward_fd_lines(fds[0], log_priority::warn, 100, r.sink());
    close(fds[0]);
    EXPECT_EQ(r.lines, (std::vector<entry>{{log_priority::warn, "first"},
                                           {log_priority::warn, "second line"},
                                           {log_priority::warn, "last without newline"}}));
}

TEST(NativeLogTest, RecognizesDevNull) {
    const int null_fd = open("/dev/null", O_WRONLY | O_CLOEXEC);
    ASSERT_GE(null_fd, 0);
    EXPECT_TRUE(kggml::runtime::fd_is_dev_null(null_fd));
    close(null_fd);

    int fds[2] = {-1, -1};
    ASSERT_EQ(pipe(fds), 0);
    EXPECT_FALSE(kggml::runtime::fd_is_dev_null(fds[1])); // e.g. an app's own stderr redirect
    close(fds[0]);
    close(fds[1]);

    std::FILE * file = std::tmpfile();
    ASSERT_NE(file, nullptr);
    EXPECT_FALSE(kggml::runtime::fd_is_dev_null(fileno(file)));
    std::fclose(file);

    EXPECT_FALSE(kggml::runtime::fd_is_dev_null(-1));
}

TEST(NativeLogTest, ForwardingSurvivesAFailingSink) {
    int fds[2] = {-1, -1};
    ASSERT_EQ(pipe(fds), 0);
    const std::string text = "boom\nkept\n";
    ASSERT_EQ(write(fds[1], text.data(), text.size()), static_cast<ssize_t>(text.size()));
    close(fds[1]);
    std::vector<std::string> lines;
    kggml::runtime::forward_fd_lines(fds[0], log_priority::warn, 100, [&lines](log_priority, std::string_view line) {
        if (line == "boom") throw std::bad_alloc();
        lines.emplace_back(line);
    });
    close(fds[0]);
    // Nothing escapes; the rest of the failing read ("kept", same chunk) is dropped with the failed line.
    EXPECT_TRUE(lines.empty());
}

TEST(NativeLogTest, ForwardingKeepsDrainingAfterAFailure) {
    int fds[2] = {-1, -1};
    ASSERT_EQ(pipe(fds), 0);
    std::atomic<bool> failed{false};
    std::vector<std::string> lines;
    const kggml::runtime::line_splitter::sink sink = [&](log_priority, std::string_view line) {
        if (!failed.load() && line == "boom") {
            failed.store(true);
            throw std::bad_alloc();
        }
        lines.emplace_back(line);
    };
    std::thread reader([&] { kggml::runtime::forward_fd_lines(fds[0], log_priority::warn, 100, sink); });
    const std::string first = "boom\n";
    ASSERT_EQ(write(fds[1], first.data(), first.size()), static_cast<ssize_t>(first.size()));
    for (int i = 0; i < 5000 && !failed.load(); ++i) usleep(1000); // the reader consumed the failing chunk alone
    const std::string second = "after\n";
    ASSERT_EQ(write(fds[1], second.data(), second.size()), static_cast<ssize_t>(second.size()));
    close(fds[1]);
    reader.join();
    close(fds[0]);
    EXPECT_TRUE(failed);
    EXPECT_EQ(lines, (std::vector<std::string>{"after"}));
}
#endif
