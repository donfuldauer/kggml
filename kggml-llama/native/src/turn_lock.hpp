// turn_lock.hpp - INTERNAL first-come-first-served lock whose waits can be given up (#415). Header-only: the engine and
// its multimodal add-on each compile it.
#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>

namespace kggml::llama {

/// A mutex for whole decodes and encodes: waiters get it in the order they came, so an engine that decodes in a loop
/// cannot keep the others out, as it could with a std::mutex. Allocates nothing. Not recursive.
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
        if (!held_ && first_ == nullptr) {
            held_ = true;
            return true;
        }
        Waiter self;
        Waiter ** end = &first_;
        while (*end != nullptr) end = &(*end)->next;
        *end = &self;
        while (held_ || first_ != &self) {
            if (aborted()) {
                Waiter ** at = &first_;
                while (*at != &self) at = &(*at)->next;
                *at = self.next;
                changed_.notify_all(); // the next in line may have been waiting for this one only
                return false;
            }
            changed_.wait_for(guard, kAbortPoll);
        }
        first_ = self.next;
        held_ = true;
        return true;
    }

    void unlock() {
        const std::lock_guard<std::mutex> guard(mutex_);
        held_ = false;
        changed_.notify_all();
    }

private:
    struct Waiter {
        Waiter * next = nullptr;
    };

    static constexpr std::chrono::milliseconds kAbortPoll{5};

    std::mutex mutex_;
    std::condition_variable changed_;
    Waiter * first_ = nullptr; // on the stacks of the waiting lock() calls, the longest-waiting first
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
