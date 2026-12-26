// turn_lock.hpp - INTERNAL first-come-first-served lock whose waits can be given up (#415). Header-only: the engine and
// its multimodal add-on each compile it.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <new>
#include <vector>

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

    /// Waits for the lock; returns false, without it, when `aborted()` is true first, also when the lock is free (looked
    /// at before every attempt, at least every 5 ms).
    template <typename Aborted>
    [[nodiscard]] bool lock(Aborted aborted) {
        std::unique_lock<std::mutex> guard(mutex_);
        if (aborted()) return false;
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
            changed_.wait_for(guard, kAbortPoll);
            if (aborted()) {
                if (queued) waiting_.erase(std::find(waiting_.begin(), waiting_.end(), ticket));
                changed_.notify_all(); // the next in line may have been waiting for this one only
                return false;
            }
        }
        if (queued) waiting_.erase(waiting_.begin());
        held_ = true;
        return true;
    }

    void unlock() {
        const std::lock_guard<std::mutex> guard(mutex_);
        held_ = false;
        changed_.notify_all();
    }

    /// For tests: -1 while the lock is free, otherwise the number of calls queued for it.
    [[nodiscard]] int32_t waiters() {
        const std::lock_guard<std::mutex> guard(mutex_);
        return held_ ? static_cast<int32_t>(waiting_.size()) : -1;
    }

private:
    static constexpr std::chrono::milliseconds kAbortPoll{5};

    std::mutex mutex_;
    std::condition_variable changed_;
    // The tickets of the waiting lock() calls, the longest-waiting first. A vector: creating one allocates nothing.
    std::vector<uint64_t> waiting_;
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

    /// Gives the lock up without unlocking it: the caller does. False when there is none.
    [[nodiscard]] bool detach() noexcept {
        const bool held = lock_ != nullptr;
        lock_ = nullptr;
        return held;
    }

private:
    TurnLock * lock_ = nullptr;
};

} // namespace kggml::llama
