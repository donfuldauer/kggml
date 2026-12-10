// native_log.cpp - ggml log / native stderr routing (native_log.hpp, issue #220).
#include "native_log.hpp"

#include <array>
#include <optional>
#include <utility>

#if !defined(_WIN32)
#    include <cerrno>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

#if defined(__ANDROID__)
#    include <android/log.h>
#    include <fcntl.h>
#    include <pthread.h>

#    include <cstdio>
#    include <thread>
#endif

namespace kggml::runtime {

namespace {

// Length of the first chunk of `text` (longer than `max_line`): `max_line` bytes, moved back by up to 3 bytes so a
// UTF-8 character is not split. Falls back to `max_line` when no boundary is that close (not UTF-8).
std::size_t chunk_length(std::string_view text, std::size_t max_line) noexcept {
    std::size_t n = max_line;
    while (n > 0 && max_line - n < 3 && (static_cast<unsigned char>(text[n]) & 0xC0U) == 0x80U) {
        --n;
    }
    return (n == 0 || (static_cast<unsigned char>(text[n]) & 0xC0U) == 0x80U) ? max_line : n;
}

} // namespace

log_priority priority_for(ggml_log_level level, log_priority previous) noexcept {
    // An if chain rather than a switch: CodeQL's build-less extraction cannot resolve ggml's enum constants and
    // reported the switch as trivial (#353). NONE, INFO and any future level map to info.
    if (level == GGML_LOG_LEVEL_DEBUG) return log_priority::debug;
    if (level == GGML_LOG_LEVEL_WARN) return log_priority::warn;
    if (level == GGML_LOG_LEVEL_ERROR) return log_priority::error;
    if (level == GGML_LOG_LEVEL_CONT) return previous;
    return log_priority::info;
}

line_splitter::line_splitter(std::size_t max_line, sink out)
    : max_line_(max_line == 0 ? 1 : max_line), out_(std::move(out)) {}

void line_splitter::write(log_priority priority, std::string_view text) {
    while (!text.empty()) {
        const std::size_t newline = text.find('\n');
        const std::string_view piece = text.substr(0, newline);
        if (pending_.empty()) pending_priority_ = priority;
        pending_.append(piece);
        drain_overlong();
        if (newline == std::string_view::npos) return;
        emit(pending_priority_, pending_);
        pending_.clear();
        text.remove_prefix(newline + 1);
    }
}

void line_splitter::discard() noexcept {
    pending_.clear(); // keeps the capacity: never allocates
}

void line_splitter::flush() {
    emit(pending_priority_, pending_);
    pending_.clear();
}

void line_splitter::drain_overlong() {
    std::size_t start = 0;
    while (pending_.size() - start > max_line_) {
        const std::string_view rest = std::string_view(pending_).substr(start);
        const std::size_t n = chunk_length(rest, max_line_);
        emit(pending_priority_, rest.substr(0, n));
        start += n;
    }
    pending_.erase(0, start);
}

void line_splitter::emit(log_priority priority, std::string_view line) {
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    while (line.size() > max_line_) {
        const std::size_t n = chunk_length(line, max_line_);
        out_(priority, line.substr(0, n));
        line.remove_prefix(n);
    }
    if (!line.empty()) out_(priority, line);
}

void log_abort_message(const char * message, std::size_t max_line, const line_splitter::sink & out) noexcept {
    if (max_line == 0) max_line = 1;
    std::string_view text = message != nullptr ? std::string_view(message) : std::string_view();
    bool emitted = false;
    try {
        while (!text.empty()) {
            const std::size_t newline = text.find('\n');
            std::string_view line = text.substr(0, newline);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            while (line.size() > max_line) {
                const std::size_t n = chunk_length(line, max_line);
                out(log_priority::fatal, line.substr(0, n));
                emitted = true;
                line.remove_prefix(n);
            }
            if (!line.empty()) {
                out(log_priority::fatal, line);
                emitted = true;
            }
            if (newline == std::string_view::npos) break;
            text.remove_prefix(newline + 1);
        }
        if (!emitted) out(log_priority::fatal, "(no message)");
    } catch (...) { // NOLINT(bugprone-empty-catch): the process is aborting; a failing sink just ends the message
    }
}

ggml_line_logger::ggml_line_logger(std::size_t max_line, line_splitter::sink out)
    : splitter_(max_line, std::move(out)) {}

void ggml_line_logger::log(ggml_log_level level, const char * text) noexcept {
    if (text == nullptr) return;
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        last_ = priority_for(level, last_);
        splitter_.write(last_, text);
    } catch (...) { // NOLINT(bugprone-empty-catch): a logger callback must never unwind into ggml
        // drop the message (out of memory, or a failing sink)
    }
}

void ggml_line_logger::callback(ggml_log_level level, const char * text, void * user_data) {
    if (user_data != nullptr) static_cast<ggml_line_logger *>(user_data)->log(level, text);
}

#if !defined(_WIN32)
bool fd_is_dev_null(int fd) noexcept {
    struct stat fd_stat {};
    struct stat null_stat {};
    if (fstat(fd, &fd_stat) != 0 || stat("/dev/null", &null_stat) != 0) return false;
    if (fd_stat.st_dev == null_stat.st_dev && fd_stat.st_ino == null_stat.st_ino) return true;
    return S_ISCHR(fd_stat.st_mode) && S_ISCHR(null_stat.st_mode) && fd_stat.st_rdev == null_stat.st_rdev;
}

void forward_fd_lines(int fd, log_priority priority, std::size_t max_line, const line_splitter::sink & out) noexcept {
    // Constructing the splitter copies `out` and may throw; without a splitter, still drain the fd so writers never
    // block on a full pipe (and never get EPIPE from a closed one).
    std::optional<line_splitter> owned;
    line_splitter * splitter = nullptr;
    try {
        splitter = &owned.emplace(max_line, out);
    } catch (...) { // NOLINT(bugprone-empty-catch): splitter stays null, the fd is only drained
    }
    std::array<char, 4096> buffer{};
    for (;;) {
        const ssize_t n = read(fd, buffer.data(), buffer.size());
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        if (splitter == nullptr) continue;
        try {
            splitter->write(priority, std::string_view(buffer.data(), static_cast<std::size_t>(n)));
        } catch (...) {
            splitter->discard(); // out of memory or a failing sink: drop the partial line, keep draining
        }
    }
    if (splitter == nullptr) return;
    try {
        splitter->flush();
    } catch (...) {
        splitter->discard();
    }
}
#endif

#if defined(__ANDROID__)
namespace {

int android_priority(log_priority priority) noexcept {
    switch (priority) {
        case log_priority::debug: return ANDROID_LOG_DEBUG;
        case log_priority::info: return ANDROID_LOG_INFO;
        case log_priority::warn: return ANDROID_LOG_WARN;
        case log_priority::error: return ANDROID_LOG_ERROR;
        case log_priority::fatal: return ANDROID_LOG_FATAL;
    }
    return ANDROID_LOG_INFO;
}

void logcat_sink(log_priority priority, std::string_view line) {
    __android_log_print(android_priority(priority), kNativeLogTag, "%.*s", static_cast<int>(line.size()), line.data());
}

// fd 2 -> pipe -> reader thread -> logcat. The thread starts before fd 2 is redirected, so a failed thread start
// never leaves stderr pointing at a pipe nobody drains (writers would block once it fills).
void install_stderr_forwarding() {
    if (!fd_is_dev_null(STDERR_FILENO)) return; // the app (or a test) redirected stderr itself: keep its redirect
    int fds[2] = {-1, -1};
    if (pipe2(fds, O_CLOEXEC) != 0) return;
    const int read_end = fds[0];
    const int write_end = fds[1];
    try {
        std::thread([read_end] {
            pthread_setname_np(pthread_self(), "kggml-stderr");
            forward_fd_lines(read_end, log_priority::warn, kLogcatMaxLine, logcat_sink);
            close(read_end);
        }).detach();
    } catch (...) {
        close(read_end);
        close(write_end);
        return;
    }
    std::fflush(stderr);
    const bool redirected = dup2(write_end, STDERR_FILENO) >= 0;
    close(write_end); // on failure the reader sees end of file and exits
    if (redirected) {
        // Unbuffered, so fprintf(stderr) output reaches logcat at once (the reader reassembles lines).
        std::setvbuf(stderr, nullptr, _IONBF, 0);
    }
}

// ggml_abort_callback_t: the abort message to logcat, synchronously (#317). ggml calls abort() right after it; the
// crash dump (debuggerd) still logs the backtrace.
void abort_to_logcat(const char * message) {
    log_abort_message(message, kLogcatMaxLine, logcat_sink);
}

void install_ggml_logger() {
    // Never destroyed: ggml may log from any thread until the process exits.
    static auto * const logger = new ggml_line_logger(kLogcatMaxLine, logcat_sink);
    ggml_log_set(&ggml_line_logger::callback, logger);
}

} // namespace
#endif

void install_native_logging() noexcept {
#if defined(__ANDROID__)
    static std::once_flag once;
    try {
        std::call_once(once, [] {
            try {
                install_stderr_forwarding();
            } catch (...) { // NOLINT(bugprone-empty-catch): logging setup must never fail runtime init
                // keep stderr as it was
            }
            install_ggml_logger();
            static_cast<void>(ggml_set_abort_callback(&abort_to_logcat)); // the previous callback (none) is not chained
        });
    } catch (...) { // NOLINT(bugprone-empty-catch): logging setup must never fail runtime init
        // ggml keeps its default logger
    }
#endif
}

} // namespace kggml::runtime
