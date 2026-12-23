// test_agent.cpp - kggml_llama_agent, the agent add-on (#407): llama.cpp's chat layer behind a C ABI. The reply
// strings and templates are those of llama.cpp's own tests/test-chat.cpp at the pinned commit (Qwen3, DeepSeek-R1,
// gpt-oss), read from the submodule's models/templates/.
#include "fixtures.hpp"
#include "kggml_llama_agent.h"
#if defined(KGGML_LLAMA_TEST_HOOKS)
#    include "kggml_llama_agent_testing.h"
#endif

#include <gtest/gtest.h>

#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace kggml::test {
namespace {

struct TemplatesDeleter {
    void operator()(kggml_llama_agent_templates * t) const noexcept { kggml_llama_agent_templates_free(t); }
};
struct SessionDeleter {
    void operator()(kggml_llama_agent_session * s) const noexcept { kggml_llama_agent_session_free(s); }
};
using TemplatesPtr = std::unique_ptr<kggml_llama_agent_templates, TemplatesDeleter>;
using SessionPtr = std::unique_ptr<kggml_llama_agent_session, SessionDeleter>;

std::string read_template(const char * name) {
    std::ifstream in(std::string(KGGML_TEST_TEMPLATES_DIR) + "/" + name, std::ios::binary);
    EXPECT_TRUE(in.good()) << name;
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

kggml_llama_chat_message message(int32_t role, const std::string & content, const std::string * reasoning = nullptr) {
    kggml_llama_chat_message m{};
    m.role = role;
    m.content = content.data();
    m.content_len = content.size();
    if (reasoning != nullptr) {
        m.reasoning = reasoning->data();
        m.reasoning_len = reasoning->size();
    }
    return m;
}

using Getter = kggml_status (*)(const kggml_llama_agent_session *, int32_t, char *, size_t, size_t *);

std::string read_part(Getter get, const kggml_llama_agent_session * s, int32_t part) {
    size_t n = 0;
    const kggml_status probe = get(s, part, nullptr, 0, &n);
    EXPECT_EQ(probe, n == 0 ? KGGML_STATUS_OK : KGGML_STATUS_BUFFER_TOO_SMALL);
    std::string out(n, '\0');
    if (n > 0) {
        EXPECT_EQ(get(s, part, out.data(), out.size(), &n), KGGML_STATUS_OK) << kggml_llama_agent_last_error();
    }
    return out;
}

std::string prompt_of(const kggml_llama_agent_session * s) {
    size_t n = 0;
    static_cast<void>(kggml_llama_agent_session_prompt(s, nullptr, 0, &n));
    std::string out(n, '\0');
    EXPECT_EQ(kggml_llama_agent_session_prompt(s, out.data(), out.size() + 1, &n), KGGML_STATUS_OK);
    return out;
}

SessionPtr start(const kggml_llama_agent_templates * t, const std::vector<kggml_llama_chat_message> & messages,
                 int32_t generation = KGGML_LLAMA_CHAT_GENERATION_PROMPT, int32_t enable_thinking = -1) {
    kggml_llama_agent_session * s = nullptr;
    size_t prompt_length = 0;
    EXPECT_EQ(kggml_llama_agent_session_init(t, messages.data(), static_cast<int32_t>(messages.size()), generation,
                                             enable_thinking, nullptr, 0, nullptr, 0, &s, &prompt_length),
              KGGML_STATUS_OK)
        << kggml_llama_agent_last_error();
    return SessionPtr(s);
}

/// A session with the tool definitions object `tools` (#408); nullptr with the status in `status` when it fails.
SessionPtr start_tools(const kggml_llama_agent_templates * t, const std::vector<kggml_llama_chat_message> & messages,
                       const std::string & tools, kggml_status * status = nullptr) {
    kggml_llama_agent_session * s = nullptr;
    size_t prompt_length = 0;
    const kggml_status st = kggml_llama_agent_session_init(t, messages.data(), static_cast<int32_t>(messages.size()),
                                                           KGGML_LLAMA_CHAT_GENERATION_PROMPT, -1, nullptr, 0,
                                                           tools.data(), tools.size(), &s, &prompt_length);
    if (status != nullptr) {
        *status = st;
    } else {
        EXPECT_EQ(st, KGGML_STATUS_OK) << kggml_llama_agent_last_error();
    }
    return SessionPtr(s);
}

int32_t tool_call_count(const kggml_llama_agent_session * s) {
    int32_t n = -1;
    EXPECT_EQ(kggml_llama_agent_session_tool_call_count(s, &n), KGGML_STATUS_OK) << kggml_llama_agent_last_error();
    return n;
}

std::string session_json(const kggml_llama_agent_session * s, int32_t what) {
    return read_part(kggml_llama_agent_session_json, s, what);
}

struct Parsed {
    std::string reasoning;       // concatenated deltas
    std::string content;         // concatenated deltas
    std::string final_reasoning; // the message
    std::string final_content;
};

#if defined(KGGML_LLAMA_TEST_HOOKS)
TemplatesPtr templates_from(const std::string & source, const std::vector<const char *> & specials = {},
                            const char * bos = "", const char * eos = "") {
    kggml_llama_agent_templates * t = nullptr;
    EXPECT_EQ(kggml_llama_agent_test_templates_init_source(source.data(), source.size(), bos, eos, specials.data(),
                                                           static_cast<int32_t>(specials.size()), &t),
              KGGML_STATUS_OK)
        << kggml_llama_agent_last_error();
    return TemplatesPtr(t);
}

/// Feeds `chunks` (the last one final) and collects the deltas and the final message.
Parsed feed_chunks(kggml_llama_agent_session * s, const std::vector<std::string> & chunks) {
    Parsed p;
    for (size_t i = 0; i < chunks.size(); ++i) {
        const bool final = i + 1 == chunks.size();
        size_t r = 0;
        size_t c = 0;
        EXPECT_EQ(
            kggml_llama_agent_test_session_feed_text(s, chunks[i].data(), chunks[i].size(), final ? 1 : 0, &r, &c),
            KGGML_STATUS_OK)
            << kggml_llama_agent_last_error();
        const std::string rd = read_part(kggml_llama_agent_session_delta, s, KGGML_LLAMA_AGENT_REASONING);
        const std::string cd = read_part(kggml_llama_agent_session_delta, s, KGGML_LLAMA_AGENT_CONTENT);
        EXPECT_EQ(rd.size(), r);
        EXPECT_EQ(cd.size(), c);
        p.reasoning += rd;
        p.content += cd;
    }
    p.final_reasoning = read_part(kggml_llama_agent_session_message, s, KGGML_LLAMA_AGENT_REASONING);
    p.final_content = read_part(kggml_llama_agent_session_message, s, KGGML_LLAMA_AGENT_CONTENT);
    return p;
}

/// Feeds `reply` in chunks of `step` bytes.
Parsed feed_text(kggml_llama_agent_session * s, const std::string & reply, size_t step) {
    std::vector<std::string> chunks;
    for (size_t at = 0; at < reply.size(); at += step) chunks.push_back(reply.substr(at, step));
    if (chunks.empty()) chunks.emplace_back();
    return feed_chunks(s, chunks);
}

const std::string kUser = "Hello";
const std::string kThinking = "I'm\nthinking";
const std::string kContent = "Hello, world!\nWhat's up?";

const std::vector<const char *> kGptOssSpecials = {"<|start|>",     "<|end|>",    "<|message|>", "<|channel|>",
                                                   "<|constrain|>", "<|return|>", "<|call|>"};

const std::string kWeatherTools = R"({"tools": [{"type": "function", "function": {"name": "get_weather",
    "description": "The weather in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
    "required": ["city"]}}}]})";

/// Checks that the session's reply `reply` (fed in `step`-byte chunks) parses into one get_weather call for Paris.
void expect_weather_call(kggml_llama_agent_session * s, const std::string & reply, size_t step) {
    const Parsed p = feed_text(s, reply, step);
    EXPECT_EQ(tool_call_count(s), 1);
    const std::string calls = session_json(s, KGGML_LLAMA_AGENT_JSON_TOOL_CALLS);
    EXPECT_NE(calls.find(R"("name":"get_weather")"), std::string::npos) << calls;
    EXPECT_NE(calls.find("Paris"), std::string::npos) << calls;
    EXPECT_EQ(p.final_content.find("get_weather"), std::string::npos) << p.final_content;
}
#endif

} // namespace

TEST(LlamaAgentAddon, VersionMatchesTheEngine) {
    EXPECT_STREQ(kggml_llama_agent_version(), kggml_llama_version());
    EXPECT_EQ(kggml_llama_agent_check_engine(), KGGML_STATUS_OK) << kggml_llama_agent_last_error();
}

TEST(LlamaAgentAddon, NullArgumentsAreRejectedWithTheAddonsOwnError) {
    kggml_llama_clear_last_error();
    kggml_llama_agent_templates * t = nullptr;
    EXPECT_EQ(kggml_llama_agent_templates_init(nullptr, nullptr, 0, &t), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(t, nullptr);
    EXPECT_NE(std::strlen(kggml_llama_agent_last_error()), 0U);
    EXPECT_STREQ(kggml_llama_last_error(), "");
    kggml_llama_agent_clear_last_error();
    EXPECT_STREQ(kggml_llama_agent_last_error(), "");

    kggml_llama_agent_session * s = nullptr;
    size_t n = 0;
    EXPECT_EQ(kggml_llama_agent_session_init(nullptr, nullptr, 0, 1, -1, nullptr, 0, nullptr, 0, &s, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_agent_session_feed(nullptr, nullptr, 0, 1, &n, &n), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_agent_session_prompt(nullptr, nullptr, 0, &n), KGGML_STATUS_INVALID_ARGUMENT);
    kggml_llama_agent_templates_free(nullptr);
    kggml_llama_agent_session_free(nullptr);
}

TEST(LlamaAgentAddon, AModelWithoutATemplateNeedsOne) {
    auto model = load_tiny_model();
    kggml_llama_agent_templates * t = nullptr;
    EXPECT_EQ(kggml_llama_agent_templates_init(model.get(), nullptr, 0, &t), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(kggml_llama_agent_last_error()).find("no chat template"), std::string::npos);
    EXPECT_EQ(kggml_llama_agent_templates_init(model.get(), "", 0, &t), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(t, nullptr);
}

TEST(LlamaAgentAddon, TheModelsOwnTemplateHasTheBudgetOfAnOverride) {
    // The analysis budget grows with the template's size, whether it comes from the caller or from the model.
    // The renderings of the analysis together build about 90 MB of strings: over the fixed 64 MiB, within the budget of
    // a template this long. Strings, not loop steps, so that sanitizer builds stay far from the 10 s deadline.
    const std::string source = "{# " + std::string(1000000, 'x') + " #}{% set big = '" + std::string(1000, 'x') +
                               "' * 5500 %}" + std::string(kTinyChatTemplate);
    const std::string path = write_tiny_chat_model(source);
    kggml_llama_model * m = nullptr;
    const kggml_status loaded = kggml_llama_model_load(path.c_str(), nullptr, &m);
    const ModelPtr model(m);
    ASSERT_EQ(loaded, KGGML_STATUS_OK) << kggml_llama_last_error();
    kggml_llama_agent_templates * t = nullptr;
    EXPECT_EQ(kggml_llama_agent_templates_init(model.get(), source.data(), source.size(), &t), KGGML_STATUS_OK)
        << kggml_llama_agent_last_error();
    const TemplatesPtr override_templates(t);
    t = nullptr;
    EXPECT_EQ(kggml_llama_agent_templates_init(model.get(), nullptr, 0, &t), KGGML_STATUS_OK)
        << kggml_llama_agent_last_error();
    const TemplatesPtr own_templates(t);
}

TEST(LlamaAgentAddon, AConversationThatRendersAlsoStartsASession) {
    // llama.cpp renders the conversation three times for a session: each rendering has the budget of one
    // kggml_llama_chat_template_apply(). One rendering of this template builds about 30 MB of strings, almost half of
    // the byte limit (only for this conversation, so the analysis at init passes).
    auto model = load_tiny_model();
    ASSERT_NE(model, nullptr);
    const std::string source = "{% if messages[0].content == 'go' %}{% set big = '" + std::string(1000, 'x') +
                               "' * 30000 %}{% endif %}" + std::string(kTinyChatTemplate);
    kggml_llama_chat_template * plain = nullptr;
    ASSERT_EQ(kggml_llama_chat_template_init(model.get(), source.data(), source.size(), KGGML_LLAMA_CHAT_TEMPLATE_AUTO,
                                             &plain),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    const std::unique_ptr<kggml_llama_chat_template, decltype(&kggml_llama_chat_template_free)> template_owner(
        plain, &kggml_llama_chat_template_free);
    kggml_llama_agent_templates * raw = nullptr;
    ASSERT_EQ(kggml_llama_agent_templates_init(model.get(), source.data(), source.size(), &raw), KGGML_STATUS_OK)
        << kggml_llama_agent_last_error();
    const TemplatesPtr t(raw);
    const std::string user = "go";
    const std::string assistant = "ok";
    std::vector<kggml_llama_chat_message> messages = {message(KGGML_LLAMA_CHAT_ROLE_USER, user),
                                                      message(KGGML_LLAMA_CHAT_ROLE_ASSISTANT, assistant)};
    for (const int32_t generation : {KGGML_LLAMA_CHAT_GENERATION_CONTINUE, KGGML_LLAMA_CHAT_GENERATION_PROMPT}) {
        if (generation == KGGML_LLAMA_CHAT_GENERATION_PROMPT) messages.pop_back(); // ends with the user
        size_t length = 0;
        ASSERT_EQ(kggml_llama_chat_template_apply(plain, messages.data(), static_cast<int32_t>(messages.size()),
                                                  generation, -1, nullptr, 0, &length),
                  KGGML_STATUS_OK)
            << kggml_llama_last_error();
        EXPECT_NE(start(t.get(), messages, generation), nullptr) << "generation " << generation;
    }
}

TEST(LlamaAgentAddon, ASessionOfARunawayTemplateExceedsItsBudget) {
    auto model = load_tiny_model();
    ASSERT_NE(model, nullptr);
    // Runs away only for a real conversation, so the analysis at init passes.
    const std::string source =
        "{% if messages[0].content == 'go' %}{% for i in range(9000) %}{% for j in range(9000) %}{% endfor %}"
        "{% endfor %}{% endif %}" +
        std::string(kTinyChatTemplate);
    kggml_llama_agent_templates * raw = nullptr;
    ASSERT_EQ(kggml_llama_agent_templates_init(model.get(), source.data(), source.size(), &raw), KGGML_STATUS_OK)
        << kggml_llama_agent_last_error();
    const TemplatesPtr t(raw);
    const std::string go = "go";
    const kggml_llama_chat_message m = message(KGGML_LLAMA_CHAT_ROLE_USER, go);
    kggml_llama_agent_session * s = nullptr;
    size_t length = 0;
    EXPECT_EQ(kggml_llama_agent_session_init(t.get(), &m, 1, KGGML_LLAMA_CHAT_GENERATION_PROMPT, -1, nullptr, 0,
                                             nullptr, 0, &s, &length),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(std::string(kggml_llama_agent_last_error()).rfind("the chat template exceeded its execution budget", 0),
              0u)
        << kggml_llama_agent_last_error();
    EXPECT_EQ(s, nullptr);
}

TEST(LlamaAgentAddon, ABrokenTemplateIsAnInvalidArgument) {
    auto model = load_tiny_model();
    const std::string broken = "{% for m in messages %}{{ m.content ";
    kggml_llama_agent_templates * t = nullptr;
    EXPECT_EQ(kggml_llama_agent_templates_init(model.get(), broken.data(), broken.size(), &t),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(t, nullptr);
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST(LlamaAgentAddon, InjectedExceptionsBecomeStatusCodes) {
    const int64_t live = kggml_llama_agent_test_live_objects();
    kggml_llama_agent_templates * t = nullptr;
    kggml_llama_agent_test_inject_fault(KGGML_LLAMA_TEST_FAULT_BAD_ALLOC);
    EXPECT_EQ(kggml_llama_agent_templates_init(nullptr, nullptr, 0, &t), KGGML_STATUS_OUT_OF_MEMORY);
    kggml_llama_agent_test_inject_fault(KGGML_LLAMA_TEST_FAULT_RUNTIME_ERROR);
    EXPECT_EQ(kggml_llama_agent_templates_init(nullptr, nullptr, 0, &t), KGGML_STATUS_NATIVE_FAILURE);
    kggml_llama_agent_test_inject_fault(KGGML_LLAMA_TEST_FAULT_NON_STD);
    EXPECT_EQ(kggml_llama_agent_templates_init(nullptr, nullptr, 0, &t), KGGML_STATUS_UNKNOWN);
    EXPECT_EQ(kggml_llama_agent_test_live_objects(), live);
}

TEST(LlamaAgentParse, Qwen3SeparatesThinkingFromContent) {
    auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
    ASSERT_NE(t, nullptr);
    {
        auto s = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)});
        ASSERT_NE(s, nullptr);
        EXPECT_NE(prompt_of(s.get()).find("<|im_start|>assistant\n"), std::string::npos);
        const Parsed p = feed_text(s.get(), "<think>" + kThinking + "</think>" + kContent, 3);
        EXPECT_EQ(p.final_reasoning, kThinking);
        EXPECT_EQ(p.final_content, kContent);
        EXPECT_EQ(p.reasoning, kThinking);
        EXPECT_EQ(p.content, kContent);
    }
    {
        // As Qwen3 writes it, with line breaks around the thinking.
        auto s = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)});
        const Parsed p = feed_text(s.get(), "<think>\n" + kThinking + "\n</think>\n\n" + kContent, 1);
        EXPECT_EQ(p.final_reasoning, kThinking + "\n");
        EXPECT_EQ(p.final_content, kContent);
        EXPECT_EQ(p.reasoning, p.final_reasoning);
        EXPECT_EQ(p.content, kContent);
    }
    {
        // A reply without thinking is all content.
        auto s = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)});
        const Parsed p = feed_text(s.get(), kContent, 1000);
        EXPECT_EQ(p.final_reasoning, "");
        EXPECT_EQ(p.final_content, kContent);
    }
}

TEST(LlamaAgentParse, Qwen3RendersReasoningOfEarlierTurns) {
    auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
    const std::string earlier = "secret plan";
    // Qwen3 keeps the reasoning of the turns after the last user message only: here, the continued turn.
    auto s =
        start(t.get(),
              {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser), message(KGGML_LLAMA_CHAT_ROLE_ASSISTANT, "Hel", &earlier)},
              KGGML_LLAMA_CHAT_GENERATION_CONTINUE);
    ASSERT_NE(s, nullptr);
    const std::string prompt = prompt_of(s.get());
    EXPECT_NE(prompt.find("<think>\nsecret plan\n</think>"), std::string::npos) << prompt;
    EXPECT_EQ(prompt.substr(prompt.size() - 3), "Hel") << prompt;
}

TEST(LlamaAgentParse, DeepSeekR1ThinkingIsForcedOpen) {
    auto t = templates_from(read_template("deepseek-ai-DeepSeek-R1-Distill-Llama-8B.jinja"));
    ASSERT_NE(t, nullptr);
    auto s = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)}, KGGML_LLAMA_CHAT_GENERATION_PROMPT, 1);
    ASSERT_NE(s, nullptr);
    const Parsed p = feed_text(s.get(), kThinking + "</think>" + kContent, 2);
    EXPECT_EQ(p.final_reasoning, kThinking);
    EXPECT_EQ(p.final_content, kContent);
    EXPECT_EQ(p.reasoning, kThinking);
    EXPECT_EQ(p.content, kContent);
}

TEST(LlamaAgentParse, DeepSeekR1ContinuesAnAssistantMessage) {
    auto t = templates_from(read_template("deepseek-ai-DeepSeek-R1-Distill-Llama-8B.jinja"));
    auto s = start(t.get(),
                   {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser), message(KGGML_LLAMA_CHAT_ROLE_ASSISTANT, "Hello, ")},
                   KGGML_LLAMA_CHAT_GENERATION_CONTINUE, 1);
    ASSERT_NE(s, nullptr);
    const std::string prompt = prompt_of(s.get());
    EXPECT_EQ(prompt.substr(prompt.size() - 7), "Hello, ") << prompt;
    const Parsed p = feed_text(s.get(), "world!\nWhat's up?", 4);
    // The continued text is part of the message, not of a delta.
    EXPECT_EQ(p.final_content, kContent);
    EXPECT_EQ(p.content, "world!\nWhat's up?");
}

TEST(LlamaAgentParse, TheEnginesRendererClosesAnOpenedReasoningBlockAsTheChatLayerDoes) {
    auto model = load_tiny_model();
    ASSERT_NE(model, nullptr);
    const std::string prefill = "{\"name\":";
    const std::vector<kggml_llama_chat_message> messages = {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser),
                                                            message(KGGML_LLAMA_CHAT_ROLE_ASSISTANT, prefill)};
    for (const char * file : {"Qwen-QwQ-32B.jinja", "Qwen3.5-4B.jinja", "MiniMax-M2.jinja", "Cohere2MoE.jinja",
                              "deepseek-ai-DeepSeek-V3.1.jinja", "deepseek-ai-DeepSeek-R1-Distill-Qwen-32B.jinja"}) {
        SCOPED_TRACE(file);
        const std::string source = read_template(file);
        auto t = templates_from(source);
        auto s = start(t.get(), messages, KGGML_LLAMA_CHAT_GENERATION_CONTINUE, 1);
        ASSERT_NE(s, nullptr);

        kggml_llama_chat_template * raw = nullptr;
        ASSERT_EQ(kggml_llama_chat_template_init(model.get(), source.data(), source.size(),
                                                 KGGML_LLAMA_CHAT_TEMPLATE_AUTO, &raw),
                  KGGML_STATUS_OK)
            << kggml_llama_last_error();
        const std::unique_ptr<kggml_llama_chat_template, void (*)(kggml_llama_chat_template *)> own(
            raw, kggml_llama_chat_template_free);
        size_t n = 0;
        ASSERT_EQ(kggml_llama_chat_template_apply(raw, messages.data(), static_cast<int32_t>(messages.size()),
                                                  KGGML_LLAMA_CHAT_GENERATION_CONTINUE, 1, nullptr, 0, &n),
                  KGGML_STATUS_OK)
            << kggml_llama_last_error();
        std::string rendered(n, '\0');
        ASSERT_EQ(kggml_llama_chat_template_result(raw, rendered.data(), rendered.size(), &n), KGGML_STATUS_OK);
        // From the assistant's turn on: BOS texts and default system messages depend on the vocabulary given.
        const std::string expected = prompt_of(s.get());
        const size_t user_e = expected.rfind(kUser);
        const size_t user_r = rendered.rfind(kUser);
        ASSERT_NE(user_e, std::string::npos);
        ASSERT_NE(user_r, std::string::npos);
        EXPECT_EQ(rendered.substr(user_r), expected.substr(user_e));
    }
}

TEST(LlamaAgentParse, GptOssChannelsSplitAnalysisFromFinal) {
    auto t = templates_from(read_template("openai-gpt-oss-120b.jinja"), kGptOssSpecials);
    ASSERT_NE(t, nullptr);
    auto s = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)});
    ASSERT_NE(s, nullptr);
    // One chunk per token, as a model generates them: a special token is never split.
    const Parsed p =
        feed_chunks(s.get(), {"<|channel|>", "analysis", "<|message|>", "I'm", "\nthinking", "<|end|>", "<|start|>",
                              "assistant", "<|channel|>", "final", "<|message|>", "Hello, ", "world!\nWhat's up?"});
    EXPECT_EQ(p.final_reasoning, kThinking);
    EXPECT_EQ(p.final_content, kContent);
    EXPECT_EQ(p.reasoning, kThinking);
    EXPECT_EQ(p.content, kContent);
}

TEST(LlamaAgentParse, ACutOffReplyKeepsWhatWasParsed) {
    auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
    auto s = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)});
    const Parsed p = feed_text(s.get(), "<think>" + kThinking, 4);
    EXPECT_EQ(p.final_reasoning, kThinking);
    EXPECT_EQ(p.reasoning, kThinking);
    EXPECT_EQ(p.final_content, "");
    size_t r = 0;
    size_t c = 0;
    EXPECT_EQ(kggml_llama_agent_test_session_feed_text(s.get(), "x", 1, 1, &r, &c), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(LlamaAgentParse, DeltasNeverSplitAUtf8Character) {
    auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
    auto s = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)});
    const std::string text = "Gr\xC3\xBC\xC3\x9F"
                             "e \xF0\x9F\x99\x82!";
    std::string seen;
    for (size_t i = 0; i < text.size(); ++i) {
        size_t r = 0;
        size_t c = 0;
        const bool final = i + 1 == text.size();
        ASSERT_EQ(kggml_llama_agent_test_session_feed_text(s.get(), text.data() + i, 1, final ? 1 : 0, &r, &c),
                  KGGML_STATUS_OK)
            << kggml_llama_agent_last_error();
        const std::string d = read_part(kggml_llama_agent_session_delta, s.get(), KGGML_LLAMA_AGENT_CONTENT);
        if (!d.empty()) {
            const auto last = static_cast<unsigned char>(d.back());
            EXPECT_TRUE(last < 0x80 || (last & 0xC0U) == 0x80U) << "delta ends inside a character";
        }
        seen += d;
    }
    EXPECT_EQ(seen, text);
}

TEST(LlamaAgentParse, ATemplateWithoutMarkersIsContentOnly) {
    auto t = templates_from(kTinyChatTemplate, {}, "<s>", "</s>");
    ASSERT_NE(t, nullptr);
    auto s = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)});
    ASSERT_NE(s, nullptr);
    const Parsed p = feed_text(s.get(), "<think>a</think>b", 3);
    EXPECT_EQ(p.final_reasoning, "");
    EXPECT_EQ(p.final_content + p.final_reasoning, p.content + p.reasoning);
}

TEST(LlamaAgentParse, SessionInputsAreValidated) {
    auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
    const std::vector<kggml_llama_chat_message> user{message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)};
    kggml_llama_agent_session * s = nullptr;
    size_t n = 0;
    EXPECT_EQ(kggml_llama_agent_session_init(t.get(), user.data(), 1, 3, -1, nullptr, 0, nullptr, 0, &s, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_agent_session_init(t.get(), user.data(), 1, KGGML_LLAMA_CHAT_GENERATION_CONTINUE, -1, nullptr,
                                             0, nullptr, 0, &s, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    const std::string not_object = "[1]";
    EXPECT_EQ(kggml_llama_agent_session_init(t.get(), user.data(), 1, 1, -1, not_object.data(), not_object.size(),
                                             nullptr, 0, &s, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    const std::string bad_json = "{";
    EXPECT_EQ(kggml_llama_agent_session_init(t.get(), user.data(), 1, 1, -1, bad_json.data(), bad_json.size(), nullptr,
                                             0, &s, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(s, nullptr);
    const std::string vars = R"({"enable_thinking": false})";
    ASSERT_EQ(
        kggml_llama_agent_session_init(t.get(), user.data(), 1, 1, -1, vars.data(), vars.size(), nullptr, 0, &s, &n),
        KGGML_STATUS_OK)
        << kggml_llama_agent_last_error();
    SessionPtr owned(s);
    EXPECT_EQ(prompt_of(s).size(), n);
    EXPECT_EQ(kggml_llama_agent_session_delta(s, 2, nullptr, 0, &n), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(LlamaAgentTools, Qwen3ParsesAToolCallAndConstrainsItLazily) {
    auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
    auto s = start_tools(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)}, kWeatherTools);
    ASSERT_NE(s, nullptr);
    EXPECT_NE(prompt_of(s.get()).find("get_weather"), std::string::npos) << "the tools are rendered";
    const std::string constraints = session_json(s.get(), KGGML_LLAMA_AGENT_JSON_CONSTRAINTS);
    EXPECT_NE(constraints.find(R"("lazy":true)"), std::string::npos) << constraints;
    EXPECT_NE(constraints.find("get_weather"), std::string::npos) << constraints;
    EXPECT_NE(constraints.find("tool_call"), std::string::npos) << "a trigger: " << constraints;
    EXPECT_EQ(tool_call_count(s.get()), 0);
    expect_weather_call(
        s.get(), "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>", 5);
}

TEST(LlamaAgentTools, Qwen3CountsACallOnlyOnceItIsComplete) {
    auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
    auto s = start_tools(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)},
                         R"({"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object",
                             "properties": {"x": {"type": "integer"}}}}}], "parallel_tool_calls": true})");
    ASSERT_NE(s, nullptr);
    const std::string first = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}\n</tool_call>\n";
    const std::string second = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 2}}\n</tool_call>";
    size_t r = 0;
    size_t c = 0;
    ASSERT_EQ(kggml_llama_agent_test_session_feed_text(s.get(), first.data(), first.size(), 0, &r, &c), KGGML_STATUS_OK)
        << kggml_llama_agent_last_error();
    // The first call may still grow until the reply goes on.
    EXPECT_EQ(tool_call_count(s.get()), 0);
    // Once the second call has a name, the first one is complete.
    const size_t split = second.find("\"arguments\"");
    ASSERT_EQ(kggml_llama_agent_test_session_feed_text(s.get(), second.data(), split, 0, &r, &c), KGGML_STATUS_OK);
    EXPECT_EQ(tool_call_count(s.get()), 1);
    const std::string rest = second.substr(split);
    ASSERT_EQ(kggml_llama_agent_test_session_feed_text(s.get(), rest.data(), rest.size(), 1, &r, &c), KGGML_STATUS_OK);
    EXPECT_EQ(tool_call_count(s.get()), 2);
    const std::string calls = session_json(s.get(), KGGML_LLAMA_AGENT_JSON_TOOL_CALLS);
    EXPECT_NE(calls.find(R"({\"x\": 1})"), std::string::npos) << calls;
    EXPECT_NE(calls.find(R"({\"x\": 2})"), std::string::npos) << calls;
}

TEST(LlamaAgentTools, RequiredToolChoiceIsNotLazy) {
    auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
    const std::string tools = kWeatherTools.substr(0, kWeatherTools.size() - 1) + R"(, "tool_choice": "required"})";
    auto s = start_tools(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)}, tools);
    ASSERT_NE(s, nullptr);
    const std::string constraints = session_json(s.get(), KGGML_LLAMA_AGENT_JSON_CONSTRAINTS);
    EXPECT_NE(constraints.find(R"("lazy":false)"), std::string::npos) << constraints;
    EXPECT_NE(constraints.find("get_weather"), std::string::npos) << constraints;
}

TEST(LlamaAgentTools, NoToolsMeansNoConstraints) {
    auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
    auto s = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)});
    const std::string constraints = session_json(s.get(), KGGML_LLAMA_AGENT_JSON_CONSTRAINTS);
    EXPECT_NE(constraints.find(R"("grammar":"")"), std::string::npos) << constraints;
    EXPECT_EQ(session_json(s.get(), KGGML_LLAMA_AGENT_JSON_TOOL_CALLS), "[]");
    EXPECT_EQ(tool_call_count(s.get()), 0);
    std::string buffer(4, '\0');
    size_t n = 0;
    EXPECT_EQ(kggml_llama_agent_session_json(s.get(), 2, buffer.data(), buffer.size(), &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_agent_session_tool_call_count(s.get(), nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    int32_t count = 0;
    EXPECT_EQ(kggml_llama_agent_session_tool_call_count(nullptr, &count), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(LlamaAgentTools, Llama32ParsesABareJsonCall) {
    auto t = templates_from(read_template("meta-llama-Llama-3.2-3B-Instruct.jinja"));
    auto s = start_tools(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)}, kWeatherTools);
    ASSERT_NE(s, nullptr);
    expect_weather_call(s.get(), R"({"name": "get_weather", "parameters": {"city": "Paris"}})", 4);
}

TEST(LlamaAgentTools, MistralNemoParsesCallsWithIds) {
    auto t = templates_from(read_template("mistralai-Mistral-Nemo-Instruct-2407.jinja"), {"[TOOL_CALLS]"});
    auto s = start_tools(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)}, kWeatherTools);
    ASSERT_NE(s, nullptr);
    expect_weather_call(
        s.get(), R"([TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}, "id": "123456789"}])", 6);
    EXPECT_NE(session_json(s.get(), KGGML_LLAMA_AGENT_JSON_TOOL_CALLS).find("123456789"), std::string::npos);
}

TEST(LlamaAgentTools, GptOssParsesACallOnItsChannel) {
    auto t = templates_from(read_template("openai-gpt-oss-120b.jinja"), kGptOssSpecials);
    auto s = start_tools(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)}, kWeatherTools);
    ASSERT_NE(s, nullptr);
    const Parsed p = feed_chunks(s.get(), {"<|channel|>", "commentary", " to=functions.get_weather", "<|message|>",
                                           R"({"city": "Paris"})", "<|call|>"});
    EXPECT_EQ(tool_call_count(s.get()), 1);
    const std::string calls = session_json(s.get(), KGGML_LLAMA_AGENT_JSON_TOOL_CALLS);
    EXPECT_NE(calls.find("get_weather"), std::string::npos) << calls << " / " << p.final_content;
}

TEST(LlamaAgentTools, ToolResultsAndEarlierCallsAreRendered) {
    auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
    const std::string none;
    const std::string result = "sunny, 21 C";
    const std::vector<kggml_llama_chat_message> messages{message(KGGML_LLAMA_CHAT_ROLE_USER, kUser),
                                                         message(KGGML_LLAMA_CHAT_ROLE_ASSISTANT, none),
                                                         message(KGGML_LLAMA_AGENT_ROLE_TOOL, result)};
    const std::string tools = kWeatherTools.substr(0, kWeatherTools.size() - 1) +
                              R"(, "messages": [{}, {"tool_calls": [{"id": "call_1", "name": "get_weather",
                              "arguments": "{\"city\": \"Paris\"}"}]}, {"tool_call_id": "call_1", "name": "get_weather"}]})";
    auto s = start_tools(t.get(), messages, tools);
    ASSERT_NE(s, nullptr);
    const std::string prompt = prompt_of(s.get());
    EXPECT_NE(prompt.find("<tool_response>\nsunny, 21 C\n</tool_response>"), std::string::npos) << prompt;
    EXPECT_NE(prompt.find(R"("name": "get_weather")"), std::string::npos) << prompt;
    EXPECT_NE(prompt.find("Paris"), std::string::npos) << prompt;
}

TEST(LlamaAgentTools, ToolDefinitionsAreValidated) {
    auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
    const std::vector<kggml_llama_chat_message> user{message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)};
    const std::vector<std::string> invalid{
        "{",
        "[]",
        R"({"tools": {}})",
        R"({"tools": [{"type": "function", "function": {"name": ""}}]})",
        R"({"tools": [{"type": "function", "function": {"name": "f"}}, {"type": "function", "function": {"name": "f"}}]})",
        R"({"tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": {"type": "function",
            "function": {"name": "g"}}})",
        R"({"tool_choice": "required"})",
        R"({"tool_choice": "sometimes"})",
        R"({"parallel_tool_calls": "yes"})",
        R"({"messages": [{}, {}]})",
        R"({"messages": [{"tool_calls": "x"}]})",
    };
    for (const auto & tools : invalid) {
        kggml_status st = KGGML_STATUS_OK;
        auto s = start_tools(t.get(), user, tools, &st);
        EXPECT_EQ(st, KGGML_STATUS_INVALID_ARGUMENT) << tools;
        EXPECT_EQ(s, nullptr) << tools;
    }
    kggml_llama_agent_session * s = nullptr;
    size_t n = 0;
    EXPECT_EQ(kggml_llama_agent_session_init(t.get(), user.data(), 1, 1, -1, nullptr, 0, nullptr, 3, &s, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    const std::string huge(KGGML_LLAMA_AGENT_MAX_TOOLS_JSON + 1, ' ');
    EXPECT_EQ(
        kggml_llama_agent_session_init(t.get(), user.data(), 1, 1, -1, nullptr, 0, huge.data(), huge.size(), &s, &n),
        KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(s, nullptr);
}

TEST(LlamaAgentParse, ObjectsAreFreed) {
    const int64_t live = kggml_llama_agent_test_live_objects();
    {
        auto t = templates_from(read_template("Qwen-Qwen3-0.6B.jinja"));
        auto s = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, kUser)});
        EXPECT_EQ(kggml_llama_agent_test_live_objects(), live + 2);
    }
    EXPECT_EQ(kggml_llama_agent_test_live_objects(), live);
}
#endif

TEST(LlamaAgentModel, ParsesTheTokensOfARealVocabulary) {
    auto model = load_tiny_model();
    ASSERT_NE(model, nullptr);
    const std::string source = read_template("Qwen-Qwen3-0.6B.jinja");
    kggml_llama_agent_templates * raw = nullptr;
    ASSERT_EQ(kggml_llama_agent_templates_init(model.get(), source.data(), source.size(), &raw), KGGML_STATUS_OK)
        << kggml_llama_agent_last_error();
    TemplatesPtr t(raw);
    const std::string user = "Hi";
    auto s = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, user)});
    ASSERT_NE(s, nullptr);
    EXPECT_NE(prompt_of(s.get()).find("<|im_start|>user\nHi<|im_end|>"), std::string::npos);

    // The tiny vocabulary spells the reply with letters and byte-fallback tokens.
    const std::string reply = "<think>ab</think>z";
    std::vector<kggml_llama_token> tokens(64);
    int32_t n = 0;
    ASSERT_EQ(kggml_llama_tokenize(model.get(), reply.data(), reply.size(), 0, 0, tokens.data(),
                                   static_cast<int32_t>(tokens.size()), &n),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    tokens.resize(static_cast<size_t>(n));
    std::string reasoning;
    std::string content;
    for (size_t i = 0; i < tokens.size(); ++i) {
        size_t r = 0;
        size_t c = 0;
        const bool final = i + 1 == tokens.size();
        ASSERT_EQ(kggml_llama_agent_session_feed(s.get(), &tokens[i], 1, final ? 1 : 0, &r, &c), KGGML_STATUS_OK)
            << kggml_llama_agent_last_error();
        reasoning += read_part(kggml_llama_agent_session_delta, s.get(), KGGML_LLAMA_AGENT_REASONING);
        content += read_part(kggml_llama_agent_session_delta, s.get(), KGGML_LLAMA_AGENT_CONTENT);
    }
    // SentencePiece puts a space in front of the first word.
    EXPECT_NE(reasoning.find("ab"), std::string::npos) << reasoning;
    EXPECT_EQ(reasoning.find("think"), std::string::npos) << reasoning;
    EXPECT_EQ(content, "z");

    const kggml_llama_token outside = kTinyVocab;
    size_t r = 0;
    size_t c = 0;
    auto s2 = start(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, user)});
    EXPECT_EQ(kggml_llama_agent_session_feed(s2.get(), &outside, 1, 0, &r, &c), KGGML_STATUS_INVALID_ARGUMENT);
}

TEST(LlamaAgentModel, ConstrainsAndParsesAToolCallInARealVocabulary) {
    auto model = load_tiny_model();
    ASSERT_NE(model, nullptr);
    // The Hermes / Qwen call format in the tiny model's turn format.
    const std::string source =
        "{{ bos_token }}{% if tools %}tools{% for t in tools %} {{ t['function']['name'] }}{% endfor %}</s>{% endif %}"
        "{% for m in messages %}{{ m['role'] }} {% if m['tool_calls'] %}{% for c in m['tool_calls'] %}<tool_call>"
        "{{ {'name': c['function']['name'], 'arguments': c['function']['arguments']} | tojson }}</tool_call>"
        "{% endfor %}{% else %}{{ m['content'] }}{% endif %}</s>{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}";
    kggml_llama_agent_templates * raw = nullptr;
    ASSERT_EQ(kggml_llama_agent_templates_init(model.get(), source.data(), source.size(), &raw), KGGML_STATUS_OK)
        << kggml_llama_agent_last_error();
    TemplatesPtr t(raw);
    const std::string user = "Hi";
    const std::string tools =
        R"({"tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object",
        "properties": {}}}}], "tool_choice": "required"})";
    auto s = start_tools(t.get(), {message(KGGML_LLAMA_CHAT_ROLE_USER, user)}, tools);
    ASSERT_NE(s, nullptr);
    EXPECT_NE(prompt_of(s.get()).find("tools ping</s>"), std::string::npos) << prompt_of(s.get());

    // A required call: the grammar is not lazy and starts with the generation prompt, which the prefill tokens spell.
    const std::string constraints = session_json(s.get(), KGGML_LLAMA_AGENT_JSON_CONSTRAINTS);
    EXPECT_NE(constraints.find(R"("lazy":false)"), std::string::npos) << constraints;
    EXPECT_EQ(constraints.find(R"("prefill":[])"), std::string::npos) << constraints;
    EXPECT_NE(constraints.find("tool_call"), std::string::npos) << constraints;

    // The vocabulary spells the call with letters and byte-fallback tokens.
    const std::string reply = R"(<tool_call>{"name": "ping", "arguments": {}}</tool_call>)";
    std::vector<kggml_llama_token> tokens(256);
    int32_t n = 0;
    ASSERT_EQ(kggml_llama_tokenize(model.get(), reply.data(), reply.size(), 0, 0, tokens.data(),
                                   static_cast<int32_t>(tokens.size()), &n),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    tokens.resize(static_cast<size_t>(n));
    std::string content;
    for (size_t i = 0; i < tokens.size(); ++i) {
        size_t r = 0;
        size_t c = 0;
        const bool final = i + 1 == tokens.size();
        ASSERT_EQ(kggml_llama_agent_session_feed(s.get(), &tokens[i], 1, final ? 1 : 0, &r, &c), KGGML_STATUS_OK)
            << kggml_llama_agent_last_error();
        content += read_part(kggml_llama_agent_session_delta, s.get(), KGGML_LLAMA_AGENT_CONTENT);
    }
    EXPECT_EQ(content.find("tool_call"), std::string::npos) << content;
    EXPECT_EQ(tool_call_count(s.get()), 1);
    const std::string calls = session_json(s.get(), KGGML_LLAMA_AGENT_JSON_TOOL_CALLS);
    EXPECT_NE(calls.find(R"("name":"ping")"), std::string::npos) << calls;
}

} // namespace kggml::test
