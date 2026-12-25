// jinja_budget.cpp - execution budget of llama.cpp's Jinja engine (issue #335); see jinja_budget.hpp.
#include "jinja_budget.hpp"

// llama.cpp common/ (SYSTEM include directory: third-party code).
#include "jinja/value.h"

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

namespace kggml::llama::jinja_budget {

namespace {

constexpr std::uint64_t kBaseSteps = 4'000'000;
constexpr std::uint64_t kBaseItems = 1'000'000;
constexpr std::uint64_t kBaseBytes = std::uint64_t{64} << 20; // 64 MiB
constexpr std::uint64_t kStepsPerInputByte = 16;
constexpr std::uint64_t kItemsPerInputByte = 4;
constexpr std::uint64_t kBytesPerInputByte = 64;
constexpr std::uint64_t kStepsPerMessagePair = 64; // x messages^2
constexpr std::uint64_t kItemsPerMessagePair = 16; // x messages^2
constexpr std::chrono::milliseconds kMaxTime{10'000};
/// Deadline per message pair, in microseconds: templates that look at every message for every message are quadratic
/// (google-gemma-4-31B-it takes 1.5 s for 1000 messages on a desktop CPU, many times that on a slow device).
constexpr std::uint64_t kMicrosPerMessagePair = 20;
/// Upper bound of the deadline, however long the conversation.
constexpr std::chrono::milliseconds kMaxTimeCap{120'000};
/// Steps between two deadline checks (a clock read costs more than a step).
constexpr std::uint64_t kClockInterval = 256;
/// Copy work (bytes, or kCopyUnitsPerItem per entry) between two deadline checks.
constexpr std::uint64_t kCopyClockInterval = std::uint64_t{1} << 20;
/// Copy work of one array entry (a shared_ptr copy).
constexpr std::uint64_t kCopyUnitsPerItem = 16;

std::string timeout_message(const Limits & limits) {
    return "the chat template exceeded its execution budget (ran longer than " + std::to_string(limits.time.count()) +
           " ms); it may loop or build huge values: use a template from a trusted source";
}

} // namespace

struct Budget::State {
    Limits limits{};
    std::chrono::steady_clock::time_point deadline;
    std::uint64_t steps = 0;
    std::uint64_t bytes = 0;
    std::uint64_t items = 0;
    std::uint64_t next_clock = kClockInterval;
    std::uint64_t copied = 0; // copy work, never limited: it only moves the deadline check forward
    std::uint64_t next_copy_clock = kCopyClockInterval;
    std::string exhausted; // the first limit hit; empty while within the budget

    [[noreturn]] void fail(std::string what) {
        if (exhausted.empty()) exhausted = std::move(what);
        throw Exceeded(exhausted);
    }
    void throw_if_exhausted() const {
        if (!exhausted.empty()) throw Exceeded(exhausted);
    }
    static std::uint64_t add_sat(std::uint64_t a, std::uint64_t b) noexcept {
        return b > std::numeric_limits<std::uint64_t>::max() - a ? std::numeric_limits<std::uint64_t>::max() : a + b;
    }
    void add(std::uint64_t & counter, std::uint64_t n, std::uint64_t limit, const char * what) {
        throw_if_exhausted();
        counter = add_sat(counter, n);
        if (counter > limit) {
            fail(std::string("the chat template exceeded its execution budget (more than ") + std::to_string(limit) +
                 " " + what + "); it may loop or build huge values: use a template from a trusted source");
        }
    }
    void tick(std::uint64_t n) {
        add(steps, n, limits.steps, "execution steps");
        if (steps >= next_clock) {
            next_clock = add_sat(steps, kClockInterval);
            if (std::chrono::steady_clock::now() > deadline) {
                fail(timeout_message(limits));
            }
        }
    }
    void copy(std::uint64_t n) {
        throw_if_exhausted();
        copied = add_sat(copied, n);
        if (copied >= next_copy_clock) {
            next_copy_clock = add_sat(copied, kCopyClockInterval);
            if (std::chrono::steady_clock::now() > deadline) {
                fail(timeout_message(limits));
            }
        }
    }
};

namespace {

thread_local Budget::State * active = nullptr;

} // namespace

Limits limits_for_input(std::size_t input_bytes, std::size_t messages) noexcept {
    const auto in = static_cast<std::uint64_t>(input_bytes);
    const std::uint64_t pairs = mul_sat(messages, messages);
    const auto limit = [&](std::uint64_t base, std::uint64_t per_byte, std::uint64_t per_pair) {
        return Budget::State::add_sat(Budget::State::add_sat(base, mul_sat(in, per_byte)), mul_sat(pairs, per_pair));
    };
    return Limits{limit(kBaseSteps, kStepsPerInputByte, kStepsPerMessagePair), limit(kBaseBytes, kBytesPerInputByte, 0),
                  limit(kBaseItems, kItemsPerInputByte, kItemsPerMessagePair),
                  std::min(kMaxTimeCap,
                           kMaxTime + std::chrono::milliseconds(static_cast<std::int64_t>(
                                          std::min<std::uint64_t>(mul_sat(pairs, kMicrosPerMessagePair) / 1000,
                                                                  static_cast<std::uint64_t>(kMaxTimeCap.count())))))};
}

Budget::Budget(const Limits & limits) : state_(std::make_unique<State>()) {
    state_->limits = limits;
    state_->deadline = std::chrono::steady_clock::now() + limits.time;
    active = state_.get();
}

Budget::~Budget() {
    if (active == state_.get()) active = nullptr;
}

void Budget::check() const {
    state_->throw_if_exhausted();
    // The run may have ended between two sampled deadline checks.
    if (std::chrono::steady_clock::now() > state_->deadline) state_->fail(timeout_message(state_->limits));
}

std::uint64_t mul_sat(std::uint64_t a, std::uint64_t b) noexcept {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return std::numeric_limits<std::uint64_t>::max();
    return a * b;
}

void charge_step() {
    if (active != nullptr) active->tick(1);
}

void charge_steps(std::uint64_t n) {
    if (active != nullptr) active->tick(n);
}

void charge_bytes(std::uint64_t n) {
    if (active != nullptr) active->add(active->bytes, n, active->limits.bytes, "bytes of strings");
}

void charge_items(std::uint64_t n) {
    if (active != nullptr) active->add(active->items, n, active->limits.items, "array / object entries");
}

namespace {

const jinja::value_string_t * as_string(const jinja::value_t * v) noexcept {
    return dynamic_cast<const jinja::value_string_t *>(v);
}

std::uint64_t string_cost(const jinja::string & s) noexcept {
    std::uint64_t bytes = mul_sat(s.parts.size(), sizeof(jinja::string_part));
    for (const auto & part : s.parts) bytes = Budget::State::add_sat(bytes, part.val.size());
    return bytes;
}

} // namespace

void charge_work(std::uint64_t units) {
    if (active != nullptr) active->copy(units);
}

void charge_copy_items(std::uint64_t n) {
    if (active != nullptr) active->copy(mul_sat(n, kCopyUnitsPerItem));
}

void charge_copy(const jinja::string & s) {
    if (active != nullptr) active->copy(string_cost(s));
}

void charge_string(const jinja::string & s) {
    if (active != nullptr) charge_bytes(string_cost(s));
}

void charge_repeat(const jinja::string & s, std::uint64_t n) {
    if (active == nullptr) return;
    charge_steps(n);
    charge_bytes(mul_sat(string_cost(s), n));
}

void charge_value(const std::shared_ptr<jinja::value_t> & v) {
    if (active == nullptr || !v) return;
    if (const auto * s = as_string(v.get())) {
        charge_bytes(string_cost(s->val_str));
    } else if (const auto * a = dynamic_cast<const jinja::value_array_t *>(v.get())) {
        charge_items(a->val_arr.size());
    } else if (const auto * o = dynamic_cast<const jinja::value_object_t *>(v.get())) {
        charge_items(o->val_obj.size());
    }
}

void charge_container(const std::shared_ptr<jinja::value_t> & v) {
    if (active == nullptr || !v) return;
    std::uint64_t bytes = 0;
    if (const auto * a = dynamic_cast<const jinja::value_array_t *>(v.get())) {
        charge_items(a->val_arr.size());
        for (const auto & item : a->val_arr) {
            if (const auto * s = as_string(item.get())) bytes = Budget::State::add_sat(bytes, string_cost(s->val_str));
        }
    } else if (const auto * o = dynamic_cast<const jinja::value_object_t *>(v.get())) {
        charge_items(o->val_obj.size());
        for (const auto & kv : o->val_obj) {
            if (const auto * s = as_string(kv.second.get()))
                bytes = Budget::State::add_sat(bytes, string_cost(s->val_str));
        }
    } else {
        charge_value(v);
        return;
    }
    charge_bytes(bytes);
}

void charge_kept(const std::shared_ptr<jinja::value_t> & v) {
    if (active == nullptr || !v) return;
    if (const auto * s = as_string(v.get())) charge_bytes(string_cost(s->val_str));
}

void charge_json(const std::shared_ptr<jinja::value_t> & v, std::int64_t indent, std::size_t item_sep,
                 std::size_t key_sep) {
    if (active == nullptr || !v) return;
    // Entries and the deepest nesting, walked iteratively (the value may be nested as deep as the engine allows).
    std::uint64_t entries = 0;
    std::uint64_t depth = 0;
    std::vector<std::pair<const jinja::value_t *, std::uint64_t>> stack{{v.get(), 1}};
    while (!stack.empty()) {
        const auto [node, level] = stack.back();
        stack.pop_back();
        depth = std::max(depth, level);
        if (const auto * a = dynamic_cast<const jinja::value_array_t *>(node)) {
            entries = Budget::State::add_sat(entries, a->val_arr.size());
            for (const auto & item : a->val_arr) stack.emplace_back(item.get(), level + 1);
        } else if (const auto * o = dynamic_cast<const jinja::value_object_t *>(node)) {
            entries = Budget::State::add_sat(entries, o->val_obj.size());
            for (const auto & kv : o->val_obj) stack.emplace_back(kv.second.get(), level + 1);
        }
        charge_steps(1);
    }
    const std::uint64_t indentation = mul_sat(static_cast<std::uint64_t>(std::max<std::int64_t>(indent, 0)), depth);
    const std::uint64_t per_entry = Budget::State::add_sat(indentation, std::uint64_t{1} + item_sep + key_sep);
    charge_bytes(mul_sat(entries, per_entry));
}

} // namespace kggml::llama::jinja_budget
