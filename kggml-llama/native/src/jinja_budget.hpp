// jinja_budget.hpp - execution budget of llama.cpp's Jinja engine (issue #335).
//
// A chat template is untrusted: it comes with a downloaded GGUF. llama.cpp's Jinja runtime bounds recursion
// (JINJA_RECURSIVE_LIMIT) but neither loop work nor the size of what it builds, so a template such as
// `{% for i in range(100000) %}{% for j in range(100000) %}{% endfor %}{% endfor %}` or one that keeps doubling a
// string would hold the engine's serialized thread for hours or exhaust memory, and nothing could interrupt it.
//
// A Budget installed on the calling thread (kggml_llama_chat_template_init / _apply) meters the engine; patched
// copies of common/jinja/runtime.cpp and value.cpp and of common/chat-tts-norm.cpp (cmake/kggml-jinja-patch.cmake) call the charge_*() functions:
//   - steps: every AST node the runtime executes (loops, macro calls, expressions), plus the iterations of builtins
//     whose work is set by an argument (range(), string repetition);
//   - bytes: the string bytes every expression produces (plus the bookkeeping of their parts), checked before the builtins whose output an argument
//     multiplies (str * n, replace(), indent(), join(), tojson(indent=...)) allocate it;
//   - items: the array / object entries every expression produces, checked before range() builds its list;
//   - time: a wall-clock deadline (10 s, plus 20 us per message pair for long conversations, at most 120 s), checked
//     every few hundred steps and every MiB copied, as a backstop for builtins that only read.
// What is charged is what a template can keep: every new value once, when it is made. Lookups (identifiers,
// attributes, indexes) and the array append() returns are values that already exist and cost nothing; a concatenation (`s ~ t`, `l + m`) charges
// what it appends, not its whole result, so a template that builds its prompt in a variable (`ns.out = ns.out ~ x`,
// as many real ones do) is charged linearly; strings kept in containers are charged when an array / object literal
// holds them or append() adds them, and output when a block or loop emits it. Charges are cumulative over one call.
// Exhaustion is sticky: the first charge over a limit throws Exceeded and so does every later one, so a caller of
// the runtime that swallows exceptions (jinja::caps_get() ignores failed probe runs) cannot hide it; Budget::check()
// after the run turns it into the call's error (INVALID_ARGUMENT).
//
// Without an installed Budget every charge is free (the engine behaves exactly as upstream).
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace jinja {
struct string;
struct value_t;
} // namespace jinja

namespace kggml::llama::jinja_budget {

/// Limits of one metered call.
struct Limits {
    std::uint64_t steps;            ///< AST node executions + builtin iterations
    std::uint64_t bytes;            ///< string bytes produced
    std::uint64_t items;            ///< array / object entries produced
    std::chrono::milliseconds time; ///< wall-clock deadline
};

/// The limits of a call whose input (template variables, messages) is `input_bytes` long and holds `messages`
/// messages: fixed base limits far above what real templates use, plus allowances that grow with the input (bytes,
/// steps and items per input byte) and with the square of the message count (steps and items: many real templates
/// look at the whole conversation for every message), so a long conversation is never refused.
Limits limits_for_input(std::size_t input_bytes, std::size_t messages) noexcept;

/// Thrown by a charge over a limit (and by every later charge of the same Budget).
class Exceeded : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Meters the Jinja engine on the calling thread while it lives. Not nestable.
class Budget {
public:
    explicit Budget(const Limits & limits);
    ~Budget();
    Budget(const Budget &) = delete;
    Budget & operator=(const Budget &) = delete;
    Budget(Budget &&) = delete;
    Budget & operator=(Budget &&) = delete;

    /// Throws Exceeded if a limit was hit during the metered run, even if the run swallowed the exception.
    void check() const;

    struct State;

private:
    std::unique_ptr<State> state_;
};

/// One executed AST node (and the deadline check).
void charge_step();
/// `n` units of builtin work (iterations of range(), str * n).
void charge_steps(std::uint64_t n);
/// `n` string bytes about to be produced.
void charge_bytes(std::uint64_t n);
/// `n` array / object entries about to be produced.
void charge_items(std::uint64_t n);
/// A string about to be produced: its bytes plus the bookkeeping of each of its parts (a Jinja string is a list of
/// parts, so a string built one character at a time costs far more than its bytes).
void charge_string(const jinja::string & s);
/// Copy work: a copied operand (`a ~ b` copies `a`, `a + b` on arrays copies both). Never limited, since templates
/// that accumulate copy quadratically; it only samples the deadline about every MiB copied, so a run of large copies
/// cannot overshoot the time limit by more than one copy.
void charge_copy(const jinja::string & s);
/// `units` (about a byte copied each) of work whose result is charged elsewhere, such as pattern matching. Never limited,
/// like charge_copy(): it only samples the deadline.
void charge_work(std::uint64_t units);
/// Copy work of copying n array entries (see charge_copy()).
void charge_copy_items(std::uint64_t n);
/// `s * n`: n steps and n copies of the string.
void charge_repeat(const jinja::string & s, std::uint64_t n);
/// A value an expression produced: its string bytes, or its array / object entries.
void charge_value(const std::shared_ptr<jinja::value_t> & v);
/// An array / object an expression built or a concatenation appended: its entries and the bytes of the strings it
/// holds directly.
void charge_container(const std::shared_ptr<jinja::value_t> & v);
/// A value a block emits or a container keeps: its bytes if it is a string.
void charge_kept(const std::shared_ptr<jinja::value_t> & v);
/// Upper bound of the indentation tojson(indent=...) adds to `v`: indent x depth x entries, plus separators.
void charge_json(const std::shared_ptr<jinja::value_t> & v, std::int64_t indent, std::size_t item_sep,
                 std::size_t key_sep);

/// a * b, saturating at UINT64_MAX.
std::uint64_t mul_sat(std::uint64_t a, std::uint64_t b) noexcept;

} // namespace kggml::llama::jinja_budget
