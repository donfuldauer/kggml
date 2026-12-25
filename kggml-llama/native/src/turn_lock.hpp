// turn_lock.hpp - INTERNAL first-come-first-served lock whose waits can be given up (#415). Header-only: the engine and
// its multimodal add-on each compile it.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <new>

namespace kggml::llama {

/// A mutex for whole decodes and encodes: waiters get it in the order they came, so an engine that decodes in a loop
/// cannot keep the others out, as it could with a std::mutex. Not recursive.
class TurnLock {
public:
    TurnLock() = default;
    ~TurnLock() = default;
    TurnLock(const TurnLock &) = delete;
    TurnLock & operator=(const TurnLock &) = delete;
    TurnLock(TurnLock &&) = delete;
    TurnLock & operator=(TurnLock &&) = delete;

    /// Waits for the lock; returns false, without it, when `aborted()` becomes true first (looked at every 5 ms).
    template <typename Aborted>
    [[nodiscard]] bool lock(Aborted aborted) {
        std::unique_lock<std::mutex> guard(mutex_);
        if (!held_ && waiting_.empty()) {
            held_ = true;
            return true;
        }
        const uint64_t ticket = next_ticket_++;
        bool queued = true;
        try {
            waiting_.push_back(ticket);
        } catch (const std::bad_alloc &) {
            queued = false; // out of memory: takes the lock whenever it is free, out of order
        }
        while (held_ || (queued && waiting_.front() != ticket)) {
            if (aborted()) {
                if (queued) waiting_.erase(std::find(waiting_.begin(), waiting_.end(), ticket));
                changed_.notify_all(); // the next in line may have been waiting for this one only
                return false;
            }
            changed_.wait_for(guard, kAbortPoll);
        }
        if (queued) waiting_.pop_front();
        held_ = true;
        return true;
    }

    void unlock() {
        const std::lock_guard<std::mutex> guard(mutex_);
        held_ = false;
        changed_.notify_all();
    }

private:
    static constexpr std::chrono::milliseconds kAbortPoll{5};

    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<uint64_t> waiting_; // the tickets of the waiting lock() calls, the longest-waiting first
    uint64_t next_ticket_ = 0;
    bool held_ = false;
};

/// Unlocks a TurnLock at the end of the scope, once adopt()ed.
class TurnGuard {
public:
    TurnGuard() = default;
    ~TurnGuard() {
        if (lock_ != nullptr) lock_->unlock();
    }
    TurnGuard(const TurnGuard &) = delete;
    TurnGuard & operator=(const TurnGuard &) = delete;
    TurnGuard(TurnGuard &&) = delete;
    TurnGuard & operator=(TurnGuard &&) = delete;

    /// Takes over `lock`, which the calling thread holds.
    void adopt(TurnLock & lock) noexcept { lock_ = &lock; }

private:
    TurnLock * lock_ = nullptr;
};

} // namespace kggml::llama
