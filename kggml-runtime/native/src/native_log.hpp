// native_log.hpp - routing of ggml's log and of native stderr into a line-based sink (internal; not part of the C
// ABI). Issue #220: on Android stderr goes to /dev/null, so kggml_runtime installs a ggml logger and forwards fd 2 to
// logcat (tag "ggml"). Everything here except the __ANDROID__ setup is plain C++ so it builds and tests on the host.
#pragma once

#include "ggml.h"

#include <cstddef>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>

namespace kggml::runtime {

/// Severity of one forwarded log line (mapped onto ANDROID_LOG_* by the logcat sink).
enum class log_priority { debug, info, warn, error, fatal };

/// Logcat drops what exceeds its ~4 KiB entry payload, so longer lines are split into chunks of at most this many
/// bytes.
inline constexpr std::size_t kLogcatMaxLine = 4000;

/// The logcat tag of everything ggml and native stderr print.
inline constexpr const char * kNativeLogTag = "ggml";

/// Priority for a ggml log level. GGML_LOG_LEVEL_CONT continues the previous message and keeps `previous`;
/// GGML_LOG_LEVEL_NONE (and unknown values) count as info.
log_priority priority_for(ggml_log_level level, log_priority previous) noexcept;

/// Splits a stream of text fragments into lines and hands each complete line to a sink, without its newline (and
/// without a trailing '\r'). Empty lines are dropped. A line longer than `max_line` bytes is passed on in chunks of at
/// most `max_line` bytes, each cut on a UTF-8 character boundary. A partial line keeps the priority of the fragment
/// that started it. Not thread-safe: callers serialize.
class line_splitter {
public:
    using sink = std::function<void(log_priority, std::string_view)>;

    line_splitter(std::size_t max_line, sink out);

    /// Appends `text`, emitting every line it completes.
    void write(log_priority priority, std::string_view text);

    /// Emits the pending partial line, if any (end of stream).
    void flush();

    /// Drops the pending partial line without emitting it (after a failed write()). Never allocates.
    void discard() noexcept;

private:
    void emit(log_priority priority, std::string_view line);
    void drain_overlong();

    std::size_t max_line_;
    sink out_;
    std::string pending_;
    log_priority pending_priority_ = log_priority::info;
};

/// A ggml_log_callback target: serializes concurrent callers, maps the ggml level (following CONT continuations) and
/// splits the text into lines for `out`.
class ggml_line_logger {
public:
    ggml_line_logger(std::size_t max_line, line_splitter::sink out);

    void log(ggml_log_level level, const char * text) noexcept;

    /// ggml_log_callback trampoline; `user_data` is a ggml_line_logger.
    static void callback(ggml_log_level level, const char * text, void * user_data);

private:
    std::mutex mutex_;
    line_splitter splitter_;
    log_priority last_ = log_priority::info;
};

#if !defined(_WIN32)
/// True when `fd` refers to the same file as /dev/null (an unredirected Android app's stderr). False on any error.
bool fd_is_dev_null(int fd) noexcept;

/// Reads `fd` until end of file or a read error, splitting what it reads into lines for `out` at `priority`, and
/// flushes the last partial line. Does not close `fd`. Never throws: when splitting or the sink fails (out of memory),
/// the line in progress is dropped and reading goes on, so writers to the other end never block or get EPIPE.
void forward_fd_lines(int fd, log_priority priority, std::size_t max_line, const line_splitter::sink & out) noexcept;
#endif

/// Hands ggml's abort message (ggml_abort: "<file>:<line>: <what failed>") to `out` at log_priority::fatal, one call
/// per line (split like line_splitter, at most `max_line` bytes each, without newlines); "(no message)" for a null or
/// empty message. Runs while the process aborts, so it never allocates and never throws (a throwing sink stops it).
void log_abort_message(const char * message, std::size_t max_line, const line_splitter::sink & out) noexcept;

/// Android: once per process, sends ggml's log to logcat (tag kNativeLogTag) through ggml_log_set and, if fd 2 still
/// points at /dev/null, redirects it into a pipe read by a detached thread that writes each line to logcat as a
/// warning. Also installs a ggml abort callback (ggml_set_abort_callback) that writes the abort message to logcat at
/// ANDROID_LOG_FATAL synchronously, before ggml calls abort() (#317: the stderr pipe's reader thread could lose it).
/// Every failure just skips that part. No-op on other platforms.
void install_native_logging() noexcept;

} // namespace kggml::runtime
