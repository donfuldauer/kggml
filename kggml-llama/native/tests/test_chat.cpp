// Chat templates (issue #289): the model's tokenizer.chat_template, Jinja rendering of real templates shipped in the
// llama.cpp submodule (models/templates/*.jinja, read at test time: nothing is copied into this repository), builtin
// formats, the system-role merge, typed content, BOS / EOS stripping, template variables, error mapping, the
// result buffer protocol and the engine's execution budget (issue #335).
#include "fixtures.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#ifndef KGGML_TEST_TEMPLATES_DIR
#    error "KGGML_TEST_TEMPLATES_DIR must point at third_party/llama.cpp/models/templates"
#endif

using namespace kggml::test;

namespace {

struct TemplateDeleter {
    void operator()(kggml_llama_chat_template * t) const noexcept { kggml_llama_chat_template_free(t); }
};
using TemplatePtr = std::unique_ptr<kggml_llama_chat_template, TemplateDeleter>;

ModelPtr load(const std::string & path) {
    kggml_llama_model_params p{};
    kggml_llama_model_default_params(&p);
    p.vocab_only = 1;
    kggml_llama_model * m = nullptr;
    EXPECT_EQ(kggml_llama_model_load(path.c_str(), &p, &m), KGGML_STATUS_OK) << kggml_llama_last_error();
    return ModelPtr(m);
}

std::string read_template(const char * file) {
    const std::string path = std::string(KGGML_TEST_TEMPLATES_DIR) + "/" + file;
    std::ifstream in(path, std::ios::binary);
    EXPECT_TRUE(in.good()) << "cannot read " << path;
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

TemplatePtr init(const kggml_llama_model * model, const std::string & source,
                 int32_t kind = KGGML_LLAMA_CHAT_TEMPLATE_AUTO) {
    kggml_llama_chat_template * t = nullptr;
    const kggml_status s = kggml_llama_chat_template_init(model, source.data(), source.size(), kind, &t);
    EXPECT_EQ(s, KGGML_STATUS_OK) << kggml_llama_last_error();
    return TemplatePtr(t);
}

struct Msg {
    int32_t role;
    std::string content;
    std::optional<std::string> reasoning = std::nullopt;
};

Msg system_msg(std::string c) {
    return {KGGML_LLAMA_CHAT_ROLE_SYSTEM, std::move(c)};
}
Msg user_msg(std::string c) {
    return {KGGML_LLAMA_CHAT_ROLE_USER, std::move(c)};
}
Msg assistant_msg(std::string c) {
    return {KGGML_LLAMA_CHAT_ROLE_ASSISTANT, std::move(c)};
}

std::vector<kggml_llama_chat_message> raw(const std::vector<Msg> & msgs) {
    std::vector<kggml_llama_chat_message> out;
    for (const auto & m : msgs) {
        kggml_llama_chat_message r{m.role, m.content.data(), m.content.size(), nullptr, 0};
        if (m.reasoning) {
            r.reasoning = m.reasoning->data();
            r.reasoning_len = m.reasoning->size();
        }
        out.push_back(r);
    }
    return out;
}

/// apply + result; the status of apply.
kggml_status apply(kggml_llama_chat_template * t, const std::vector<Msg> & msgs, std::string & out, int32_t gen = 1,
                   int32_t thinking = -1, const std::string * vars = nullptr) {
    const auto m = raw(msgs);
    size_t n = 0;
    const kggml_status s = kggml_llama_chat_template_apply(t, m.data(), static_cast<int32_t>(m.size()), gen, thinking,
                                                           vars != nullptr ? vars->data() : nullptr,
                                                           vars != nullptr ? vars->size() : 0, &n);
    out.clear();
    if (s != KGGML_STATUS_OK) return s;
    out.resize(n);
    size_t got = 0;
    EXPECT_EQ(kggml_llama_chat_template_result(t, out.data(), out.size(), &got), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    EXPECT_EQ(got, n);
    return s;
}

std::string render(kggml_llama_chat_template * t, const std::vector<Msg> & msgs, int32_t gen = 1, int32_t thinking = -1,
                   const std::string * vars = nullptr) {
    std::string out;
    EXPECT_EQ(apply(t, msgs, out, gen, thinking, vars), KGGML_STATUS_OK) << kggml_llama_last_error();
    return out;
}

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

class ChatTemplate : public ::testing::Test {
protected:
    void SetUp() override {
        model_ = load(tiny_model_path());
        chat_model_ = load(tiny_chat_model_path());
        ASSERT_TRUE(model_);
        ASSERT_TRUE(chat_model_);
    }
    void TearDown() override {
        chat_model_.reset();
        model_.reset();
    }
    ModelPtr model_;
    ModelPtr chat_model_;
};

} // namespace

TEST_F(ChatTemplate, ModelWithoutTemplateHasNone) {
    size_t len = 99;
    int32_t present = 99;
    char buf[8];
    ASSERT_EQ(kggml_llama_model_chat_template(model_.get(), buf, sizeof(buf), &len, &present), KGGML_STATUS_OK);
    EXPECT_EQ(present, 0);
    EXPECT_EQ(len, 0u);

    kggml_llama_chat_template * t = nullptr;
    EXPECT_EQ(kggml_llama_chat_template_init(model_.get(), nullptr, 0, KGGML_LLAMA_CHAT_TEMPLATE_AUTO, &t),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(t, nullptr);
    EXPECT_TRUE(contains(kggml_llama_last_error(), "no chat template")) << kggml_llama_last_error();
    EXPECT_TRUE(contains(kggml_llama_last_error(), "chatml")) << kggml_llama_last_error();
}

TEST_F(ChatTemplate, ModelTemplateIsReadBackVerbatim) {
    size_t len = 0;
    int32_t present = 0;
    EXPECT_EQ(kggml_llama_model_chat_template(chat_model_.get(), nullptr, 0, &len, &present),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(present, 1);
    const std::string expected = kTinyChatTemplate;
    ASSERT_EQ(len, expected.size());
    std::string small(len - 1, '\0');
    EXPECT_EQ(kggml_llama_model_chat_template(chat_model_.get(), small.data(), small.size(), &len, &present),
              KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(len, expected.size());
    std::string exact(len, '\0');
    ASSERT_EQ(kggml_llama_model_chat_template(chat_model_.get(), exact.data(), exact.size(), &len, &present),
              KGGML_STATUS_OK);
    EXPECT_EQ(exact, expected);
    std::string roomy(len + 4, 'x');
    ASSERT_EQ(kggml_llama_model_chat_template(chat_model_.get(), roomy.data(), roomy.size(), &len, &present),
              KGGML_STATUS_OK);
    EXPECT_EQ(roomy.substr(0, len), expected);
    EXPECT_EQ(roomy[len], '\0');
}

TEST_F(ChatTemplate, TinyChatTemplateStripsBosAndKeepsEndOfTurn) {
    kggml_llama_chat_template * raw_t = nullptr;
    ASSERT_EQ(kggml_llama_chat_template_init(chat_model_.get(), nullptr, 0, KGGML_LLAMA_CHAT_TEMPLATE_AUTO, &raw_t),
              KGGML_STATUS_OK)
        << kggml_llama_last_error();
    TemplatePtr t(raw_t);
    int32_t is_jinja = -1;
    ASSERT_EQ(kggml_llama_chat_template_is_jinja(t.get(), &is_jinja), KGGML_STATUS_OK);
    EXPECT_EQ(is_jinja, 1);

    // The template starts with {{ bos_token }} ("<s>"); the vocabulary adds BOS, so the renderer drops it.
    EXPECT_EQ(render(t.get(), {system_msg("S"), user_msg("Hi")}), "system S</s>user Hi</s>assistant ");
    EXPECT_EQ(render(t.get(), {user_msg("Hi")}, 0), "user Hi</s>");
    EXPECT_EQ(render(t.get(), {user_msg("a"), assistant_msg("b"), user_msg("c")}),
              "user a</s>assistant b</s>user c</s>assistant ");

    // Tokenized with add_special = parse_special = 1: exactly one BOS, "</s>" parsed as the EOS (end-of-turn) token.
    const std::string prompt = render(t.get(), {user_msg("ab")});
    std::vector<kggml_llama_token> tokens(64);
    int32_t n = 0;
    ASSERT_EQ(kggml_llama_tokenize(chat_model_.get(), prompt.data(), prompt.size(), 1, 1, tokens.data(),
                                   static_cast<int32_t>(tokens.size()), &n),
              KGGML_STATUS_OK);
    tokens.resize(static_cast<size_t>(n));
    ASSERT_GE(tokens.size(), 2u);
    EXPECT_EQ(tokens[0], kTinyBos);
    EXPECT_NE(tokens[1], kTinyBos);
    int eos = 0;
    for (const auto tok : tokens) eos += tok == kTinyEos ? 1 : 0;
    EXPECT_EQ(eos, 1);
    EXPECT_EQ(kggml_llama_token_is_eog(chat_model_.get(), kTinyEos), 1);
}

TEST_F(ChatTemplate, QwenTwoPointFiveRendersEveryRole) {
    auto t = init(model_.get(), read_template("Qwen-Qwen2.5-7B-Instruct.jinja"));
    ASSERT_TRUE(t);
    EXPECT_EQ(render(t.get(), {system_msg("Be brief."), user_msg("Hi"), assistant_msg("Hello!"), user_msg("Bye")}),
              "<|im_start|>system\nBe brief.<|im_end|>\n"
              "<|im_start|>user\nHi<|im_end|>\n"
              "<|im_start|>assistant\nHello!<|im_end|>\n"
              "<|im_start|>user\nBye<|im_end|>\n"
              "<|im_start|>assistant\n");
    // Without a system message the template supplies its default one.
    EXPECT_EQ(render(t.get(), {user_msg("Hi")}, 0),
              "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
              "<|im_start|>user\nHi<|im_end|>\n");
}

TEST_F(ChatTemplate, GemmaTwoGetsTheSystemMessageMergedIntoTheFirstUserTurn) {
    // The template raises "System role not supported"; the capability probe sees that and the renderer merges.
    auto t = init(model_.get(), read_template("google-gemma-2-2b-it.jinja"));
    ASSERT_TRUE(t);
    EXPECT_EQ(render(t.get(), {system_msg("Be brief."), user_msg("Hi"), assistant_msg("Hello"), user_msg("Bye")}),
              "<start_of_turn>user\nBe brief.\nHi<end_of_turn>\n"
              "<start_of_turn>model\nHello<end_of_turn>\n"
              "<start_of_turn>user\nBye<end_of_turn>\n"
              "<start_of_turn>model\n");
    // Several leading system messages are merged in order.
    EXPECT_EQ(render(t.get(), {system_msg("A"), system_msg("B"), user_msg("Hi")}),
              "<start_of_turn>user\nA\nB\nHi<end_of_turn>\n<start_of_turn>model\n");
    // Non-alternating roles: the template's own raise_exception().
    std::string out;
    EXPECT_EQ(apply(t.get(), {user_msg("a"), user_msg("b")}, out), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_llama_last_error(), "Conversation roles must alternate")) << kggml_llama_last_error();
}

TEST_F(ChatTemplate, LlamaThreePointTwoTakesTheDateFromTheVariables) {
    auto t = init(model_.get(), read_template("meta-llama-Llama-3.2-3B-Instruct.jinja"));
    ASSERT_TRUE(t);
    const std::string vars = R"({"date_string":"26 Jul 2024"})";
    EXPECT_EQ(render(t.get(), {system_msg("Be brief."), user_msg("Hi")}, 1, -1, &vars),
              "<|start_header_id|>system<|end_header_id|>\n\n"
              "Cutting Knowledge Date: December 2023\n"
              "Today Date: 26 Jul 2024\n\n"
              "Be brief.<|eot_id|>"
              "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
              "<|start_header_id|>assistant<|end_header_id|>\n\n");
    // Without the variable the template calls strftime_now(): today's date, whatever it is.
    const std::string today = render(t.get(), {user_msg("Hi")});
    EXPECT_TRUE(contains(today, "Today Date: ")) << today;
    EXPECT_FALSE(contains(today, "26 Jul 2024")) << today;
}

TEST_F(ChatTemplate, QwenThreeHonoursEnableThinking) {
    auto t = init(model_.get(), read_template("Qwen-Qwen3-0.6B.jinja"));
    ASSERT_TRUE(t);
    const std::string base = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
    EXPECT_EQ(render(t.get(), {user_msg("Hi")}, 1, 0), base + "<think>\n\n</think>\n\n");
    EXPECT_EQ(render(t.get(), {user_msg("Hi")}, 1, 1), base);
    EXPECT_EQ(render(t.get(), {user_msg("Hi")}, 1, -1), base);
    // A requested enable_thinking wins over a variable of the same name.
    const std::string vars = R"({"enable_thinking":true})";
    EXPECT_EQ(render(t.get(), {user_msg("Hi")}, 1, 0, &vars), base + "<think>\n\n</think>\n\n");
    // ... and a variable sets it when enable_thinking is left undefined.
    const std::string off = R"({"enable_thinking":false})";
    EXPECT_EQ(render(t.get(), {user_msg("Hi")}, 1, -1, &off), base + "<think>\n\n</think>\n\n");
}

TEST_F(ChatTemplate, MistralNemoRejectsNonAlternatingRolesWithItsOwnMessage) {
    auto t = init(model_.get(), read_template("mistralai-Mistral-Nemo-Instruct-2407.jinja"));
    ASSERT_TRUE(t);
    std::string out = "stale";
    EXPECT_EQ(apply(t.get(), {user_msg("a"), user_msg("b")}, out), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_llama_last_error(), "conversation roles must alternate user/assistant"))
        << kggml_llama_last_error();
    size_t n = 99;
    EXPECT_EQ(kggml_llama_chat_template_result(t.get(), nullptr, 0, &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0u) << "a failed apply leaves an empty result";
    // An alternating conversation renders ("<s>" stripped: the vocabulary adds BOS).
    EXPECT_EQ(render(t.get(), {system_msg("S"), user_msg("a"), assistant_msg("b"), user_msg("c")}),
              "[INST]a[/INST]b</s>[INST]S\n\nc[/INST]");
}

TEST_F(ChatTemplate, ContinuingAnAssistantMessageOpensNoNewTurn) {
    auto t = init(model_.get(), read_template("Qwen-Qwen2.5-7B-Instruct.jinja"));
    ASSERT_TRUE(t);
    const std::string head = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
                             "<|im_start|>assistant\n";
    // The prefill follows the generation prompt: no <|im_end|>, no second assistant turn.
    const std::string continued =
        render(t.get(), {system_msg("Be brief."), user_msg("Hi"), assistant_msg("Sure, the answer")},
               KGGML_LLAMA_CHAT_GENERATION_CONTINUE);
    EXPECT_EQ(continued, head + "Sure, the answer");
    // An empty prefill continues from the generation prompt itself.
    EXPECT_EQ(render(t.get(), {system_msg("Be brief."), user_msg("Hi"), assistant_msg("")},
                     KGGML_LLAMA_CHAT_GENERATION_CONTINUE),
              head);

    // Builtin formats continue the same way.
    auto chatml = init(model_.get(), "chatml", KGGML_LLAMA_CHAT_TEMPLATE_BUILTIN);
    ASSERT_TRUE(chatml);
    EXPECT_EQ(render(chatml.get(), {user_msg("Hi"), assistant_msg("Hel")}, KGGML_LLAMA_CHAT_GENERATION_CONTINUE),
              "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHel");

    // The tiny chat model's own template (BOS stripped, as for any render).
    auto tiny = init(chat_model_.get(), kTinyChatTemplate);
    ASSERT_TRUE(tiny);
    EXPECT_EQ(render(tiny.get(), {user_msg("hi"), assistant_msg("ab")}, KGGML_LLAMA_CHAT_GENERATION_CONTINUE),
              "user hi</s>assistant ab");
}

TEST_F(ChatTemplate, ContinuingClosesAReasoningBlockTheGenerationPromptOpens) {
    // The expected blocks are those of llama.cpp's own chat layer (test_agent.cpp compares the two renderers).
    struct Case {
        const char * file;
        int32_t thinking;
        const char * opened;    // the end of the generation prompt
        const char * continued; // the end of the continued prompt
    };
    const std::string prefill = "{\"name\":";
    for (const Case & c : {
             Case{"Qwen-QwQ-32B.jinja", 1, "assistant\n<think>\n", "assistant\n<think></think>"},
             Case{"Qwen3.5-4B.jinja", 1, "assistant\n<think>\n", "assistant\n<think>\n\n</think>\n\n"},
             Case{"deepseek-ai-DeepSeek-V3.1.jinja", 1, "<think>", "<think></think>"},
             Case{"Cohere2MoE.jinja", 1, "<|START_THINKING|>", "<|START_THINKING|><|END_THINKING|><|START_TEXT|>"},
             // Generation prompts that open no block, or close it themselves, are followed by the content as they are.
             Case{"Qwen-QwQ-32B.jinja", -1, "<think>\n</think>", "<think>\n</think>"},
             Case{"Qwen-Qwen3-0.6B.jinja", 1, "<|im_start|>assistant\n", "<|im_start|>assistant\n"},
             Case{"Qwen-Qwen3-0.6B.jinja", 0, "<think>\n\n</think>\n\n", "<think>\n\n</think>\n\n"},
         }) {
        SCOPED_TRACE(std::string(c.file) + " thinking " + std::to_string(c.thinking));
        auto t = init(model_.get(), read_template(c.file));
        ASSERT_TRUE(t);
        const std::string opened =
            render(t.get(), {user_msg("Return JSON")}, KGGML_LLAMA_CHAT_GENERATION_PROMPT, c.thinking);
        const std::string tail = c.opened;
        ASSERT_GE(opened.size(), tail.size());
        const std::string head = opened.substr(0, opened.size() - tail.size());
        ASSERT_EQ(opened, head + tail);
        EXPECT_EQ(render(t.get(), {user_msg("Return JSON"), assistant_msg(prefill)},
                         KGGML_LLAMA_CHAT_GENERATION_CONTINUE, c.thinking),
                  head + c.continued + prefill);
        // Nothing to continue yet: the generation prompt itself.
        EXPECT_EQ(render(t.get(), {user_msg("Return JSON"), assistant_msg("")}, KGGML_LLAMA_CHAT_GENERATION_CONTINUE,
                         c.thinking),
                  opened);
    }

    // A template that refuses to render an assistant message gets the bare markers.
    auto strict = init(model_.get(), "{% for m in messages %}{% if m['role'] == 'assistant' %}"
                                     "{{ raise_exception('no assistant') }}{% endif %}{{ m['content'] }}\n{% endfor %}"
                                     "{% if add_generation_prompt %}A: <think>\n{% endif %}");
    ASSERT_TRUE(strict);
    EXPECT_EQ(render(strict.get(), {user_msg("Hi"), assistant_msg("He")}, KGGML_LLAMA_CHAT_GENERATION_CONTINUE),
              "Hi\nA: <think></think>He");

    // A marker the user wrote is not one of the generation prompt.
    auto plain = init(model_.get(), "{% for m in messages %}{{ m['content'] }}{% endfor %}"
                                    "{% if add_generation_prompt %}{{ '\\n' }}{% endif %}");
    ASSERT_TRUE(plain);
    EXPECT_EQ(render(plain.get(), {user_msg("<think>"), assistant_msg("He")}, KGGML_LLAMA_CHAT_GENERATION_CONTINUE),
              "<think>\nHe");
}

TEST_F(ChatTemplate, ContinuingNeedsAFinalAssistantMessageAndAGenerationPrompt) {
    auto t = init(model_.get(), read_template("Qwen-Qwen2.5-7B-Instruct.jinja"));
    ASSERT_TRUE(t);
    std::string out;
    EXPECT_EQ(apply(t.get(), {user_msg("Hi")}, out, KGGML_LLAMA_CHAT_GENERATION_CONTINUE),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(apply(t.get(), {}, out, KGGML_LLAMA_CHAT_GENERATION_CONTINUE), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(apply(t.get(), {user_msg("Hi"), {KGGML_LLAMA_CHAT_ROLE_ASSISTANT, "a", std::string("plan")}}, out,
                    KGGML_LLAMA_CHAT_GENERATION_CONTINUE),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(apply(t.get(), {user_msg("Hi")}, out, 3), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(apply(t.get(), {user_msg("Hi")}, out, -1), KGGML_STATUS_INVALID_ARGUMENT);

    // A template without a generation prompt cannot tell where the assistant's turn starts.
    auto plain = init(model_.get(), "{% for m in messages %}{{ m['content'] }}\n{% endfor %}");
    ASSERT_TRUE(plain);
    EXPECT_EQ(apply(plain.get(), {user_msg("Hi"), assistant_msg("He")}, out, KGGML_LLAMA_CHAT_GENERATION_CONTINUE),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_llama_last_error(), "cannot continue")) << kggml_llama_last_error();
}

TEST_F(ChatTemplate, ReasoningIsRenderedAsReasoningContent) {
    auto t = init(model_.get(), read_template("Qwen-Qwen3-0.6B.jinja"));
    ASSERT_TRUE(t);
    const std::string out =
        render(t.get(), {user_msg("Hi"), {KGGML_LLAMA_CHAT_ROLE_ASSISTANT, "Hello", std::string("greet back")}}, 0);
    EXPECT_TRUE(contains(out, "<|im_start|>assistant\n<think>\ngreet back\n</think>\n\nHello<|im_end|>")) << out;
    // Without reasoning there is no think block for that turn.
    const std::string none = render(t.get(), {user_msg("Hi"), assistant_msg("Hello")}, 0);
    EXPECT_FALSE(contains(none, "greet back")) << none;
    // A NULL reasoning with a length is rejected.
    std::vector<kggml_llama_chat_message> m{{KGGML_LLAMA_CHAT_ROLE_USER, "Hi", 2, nullptr, 3}};
    size_t n = 0;
    EXPECT_EQ(kggml_llama_chat_template_apply(t.get(), m.data(), 1, 1, -1, nullptr, 0, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
}

TEST_F(ChatTemplate, BuiltinTemplates) {
    int32_t count = 0;
    EXPECT_EQ(kggml_llama_chat_builtin_templates(nullptr, 0, &count), KGGML_STATUS_BUFFER_TOO_SMALL);
    ASSERT_GT(count, 10);
    std::vector<const char *> names(static_cast<size_t>(count) - 1);
    EXPECT_EQ(kggml_llama_chat_builtin_templates(names.data(), count - 1, &count), KGGML_STATUS_BUFFER_TOO_SMALL);
    names.resize(static_cast<size_t>(count));
    ASSERT_EQ(kggml_llama_chat_builtin_templates(names.data(), count, &count), KGGML_STATUS_OK);
    bool has_chatml = false;
    for (const char * n : names) has_chatml = has_chatml || std::strcmp(n, "chatml") == 0;
    EXPECT_TRUE(has_chatml);

    const std::vector<Msg> conversation{system_msg("S"), user_msg("Hi")};
    const std::string chatml =
        "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
    for (const int32_t kind : {KGGML_LLAMA_CHAT_TEMPLATE_BUILTIN, KGGML_LLAMA_CHAT_TEMPLATE_AUTO}) {
        auto t = init(model_.get(), "chatml", kind);
        ASSERT_TRUE(t);
        int32_t is_jinja = -1;
        ASSERT_EQ(kggml_llama_chat_template_is_jinja(t.get(), &is_jinja), KGGML_STATUS_OK);
        EXPECT_EQ(is_jinja, 0);
        EXPECT_EQ(render(t.get(), conversation), chatml);
        EXPECT_EQ(render(t.get(), conversation, 0), chatml.substr(0, chatml.size() - 22));
    }

    kggml_llama_chat_template * t = nullptr;
    const std::string unknown = "no-such-format";
    EXPECT_EQ(kggml_llama_chat_template_init(model_.get(), unknown.data(), unknown.size(),
                                             KGGML_LLAMA_CHAT_TEMPLATE_BUILTIN, &t),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(t, nullptr);
    EXPECT_TRUE(contains(kggml_llama_last_error(), "unknown builtin chat template 'no-such-format'"));
    EXPECT_TRUE(contains(kggml_llama_last_error(), "chatml")) << "the message lists the builtin names";
    // AUTO treats any other text as Jinja: plain text is a valid template that renders itself.
    auto plain = init(model_.get(), unknown);
    ASSERT_TRUE(plain);
    EXPECT_EQ(render(plain.get(), conversation), unknown);
}

TEST_F(ChatTemplate, TypedContentOnlyTemplateGetsTextParts) {
    // Reads content only as a list of parts (array access), so the probe reports typed content without string support.
    const std::string src = "{% for m in messages %}{{ m['role'] }}:{% for p in m['content'] %}"
                            "[{{ p['type'] }}={{ p['text'] }}]{% endfor %};{% endfor %}";
    auto t = init(model_.get(), src);
    ASSERT_TRUE(t);
    EXPECT_EQ(render(t.get(), {system_msg("S"), user_msg("Hi")}, 0), "system:[text=S];user:[text=Hi];");
}

TEST_F(ChatTemplate, ContentRoundTripsByLength) {
    auto t = init(model_.get(), "{% for m in messages %}<{{ m['content'] }}>{% endfor %}");
    ASSERT_TRUE(t);
    const std::string nul("a\0b", 3);
    const std::string utf8 = "\xC3\xA9\xE2\x96\x81\xF0\x9F\x98\x80"; // "é▁😀"
    // Contents are taken by length: the bytes after `content_len` (here "IGNORED") are never read.
    const std::string backing = nul + "IGNORED";
    const kggml_llama_chat_message msgs[] = {
        {KGGML_LLAMA_CHAT_ROLE_USER, backing.data(), nul.size(), nullptr, 0},
        {KGGML_LLAMA_CHAT_ROLE_ASSISTANT, utf8.data(), utf8.size(), nullptr, 0},
        {KGGML_LLAMA_CHAT_ROLE_USER, nullptr, 0, nullptr, 0},
    };
    size_t n = 0;
    ASSERT_EQ(kggml_llama_chat_template_apply(t.get(), msgs, 3, 0, -1, nullptr, 0, &n), KGGML_STATUS_OK)
        << kggml_llama_last_error();
    std::string out(n, '\0');
    ASSERT_EQ(kggml_llama_chat_template_result(t.get(), out.data(), out.size(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(out, "<" + nul + "><" + utf8 + "><>");
}

TEST_F(ChatTemplate, InvalidVariablesAndArgumentsAreInvalidArgument) {
    auto t = init(model_.get(), "{{ x }}");
    ASSERT_TRUE(t);
    std::string out;
    const std::string not_json = "{\"x\": ";
    EXPECT_EQ(apply(t.get(), {user_msg("a")}, out, 1, -1, &not_json), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_STRNE(kggml_llama_last_error(), "");
    const std::string array = "[1, 2]";
    EXPECT_EQ(apply(t.get(), {user_msg("a")}, out, 1, -1, &array), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_llama_last_error(), "JSON object")) << kggml_llama_last_error();
    const std::string vars = R"({"x": "value of x"})";
    EXPECT_EQ(render(t.get(), {user_msg("a")}, 1, -1, &vars), "value of x");

    const std::vector<Msg> msgs{user_msg("a")};
    const auto m = raw(msgs);
    size_t n = 0;
    kggml_llama_chat_message bad_role = m[0];
    bad_role.role = 7;
    EXPECT_EQ(kggml_llama_chat_template_apply(t.get(), &bad_role, 1, 1, -1, nullptr, 0, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_TRUE(contains(kggml_llama_last_error(), "invalid role 7")) << kggml_llama_last_error();
    kggml_llama_chat_message null_content{KGGML_LLAMA_CHAT_ROLE_USER, nullptr, 3, nullptr, 0};
    EXPECT_EQ(kggml_llama_chat_template_apply(t.get(), &null_content, 1, 1, -1, nullptr, 0, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_template_apply(t.get(), m.data(), 1, 1, 2, nullptr, 0, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_template_apply(t.get(), m.data(), -1, 1, -1, nullptr, 0, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_template_apply(t.get(), nullptr, 1, 1, -1, nullptr, 0, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_template_apply(t.get(), m.data(), 1, 1, -1, nullptr, 4, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_template_apply(nullptr, m.data(), 1, 1, -1, nullptr, 0, &n),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_template_apply(t.get(), m.data(), 1, 1, -1, nullptr, 0, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    // An empty conversation is the template's business: this one renders its variable (undefined -> "").
    EXPECT_EQ(kggml_llama_chat_template_apply(t.get(), nullptr, 0, 1, -1, nullptr, 0, &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0u);

    kggml_llama_chat_template * out_t = nullptr;
    EXPECT_EQ(kggml_llama_chat_template_init(nullptr, "x", 1, KGGML_LLAMA_CHAT_TEMPLATE_AUTO, &out_t),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_template_init(model_.get(), "x", 1, 5, &out_t), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_template_init(model_.get(), "", 0, KGGML_LLAMA_CHAT_TEMPLATE_AUTO, &out_t),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_template_init(model_.get(), nullptr, 3, KGGML_LLAMA_CHAT_TEMPLATE_AUTO, &out_t),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_template_init(model_.get(), "x", 1, KGGML_LLAMA_CHAT_TEMPLATE_AUTO, nullptr),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(out_t, nullptr);
    int32_t is_jinja = 0;
    EXPECT_EQ(kggml_llama_chat_template_is_jinja(nullptr, &is_jinja), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_template_result(nullptr, nullptr, 0, &n), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_model_chat_template(nullptr, nullptr, 0, &n, &is_jinja), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_chat_builtin_templates(nullptr, 0, nullptr), KGGML_STATUS_INVALID_ARGUMENT);
    kggml_llama_chat_template_free(nullptr);
}

TEST_F(ChatTemplate, UnparsableTemplateReportsThePosition) {
    // Lexer and parser errors quote the source around the failing position and mark it with a caret.
    for (const std::string src : {"{{ messages[0] }", "{{ 'unterminated }}"}) {
        kggml_llama_chat_template * t = nullptr;
        EXPECT_EQ(
            kggml_llama_chat_template_init(model_.get(), src.data(), src.size(), KGGML_LLAMA_CHAT_TEMPLATE_AUTO, &t),
            KGGML_STATUS_INVALID_ARGUMENT)
            << src;
        EXPECT_EQ(t, nullptr);
        const std::string err = kggml_llama_last_error();
        EXPECT_TRUE(contains(err, "kggml_llama_chat_template_init: ")) << err;
        EXPECT_TRUE(contains(err, "\n") && contains(err, "^")) << err;
    }
    // Some parser errors carry no position, but are still template errors.
    for (const std::string src : {"{% if %}", "{% for m in messages %}{{ m['content'] }}", "{% endfor %}"}) {
        kggml_llama_chat_template * t = nullptr;
        EXPECT_EQ(
            kggml_llama_chat_template_init(model_.get(), src.data(), src.size(), KGGML_LLAMA_CHAT_TEMPLATE_AUTO, &t),
            KGGML_STATUS_INVALID_ARGUMENT)
            << src;
        EXPECT_EQ(t, nullptr);
        EXPECT_TRUE(contains(kggml_llama_last_error(), "kggml_llama_chat_template_init: ")) << kggml_llama_last_error();
    }
}

TEST_F(ChatTemplate, ResultBufferProtocol) {
    auto t = init(model_.get(), "{% for m in messages %}{{ m['content'] }}{% endfor %}");
    ASSERT_TRUE(t);
    size_t n = 99;
    EXPECT_EQ(kggml_llama_chat_template_result(t.get(), nullptr, 0, &n), KGGML_STATUS_OK);
    EXPECT_EQ(n, 0u) << "nothing rendered yet";
    const std::string text = "hello chat";
    ASSERT_EQ(render(t.get(), {user_msg(text)}), text);

    n = 0;
    EXPECT_EQ(kggml_llama_chat_template_result(t.get(), nullptr, 0, &n), KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(n, text.size());
    std::string small(text.size() - 1, '#');
    n = 0;
    EXPECT_EQ(kggml_llama_chat_template_result(t.get(), small.data(), small.size(), &n), KGGML_STATUS_BUFFER_TOO_SMALL);
    EXPECT_EQ(n, text.size());
    EXPECT_EQ(small, std::string(text.size() - 1, '#')) << "nothing written into a too small buffer";
    std::string exact(text.size(), '#');
    ASSERT_EQ(kggml_llama_chat_template_result(t.get(), exact.data(), exact.size(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(exact, text);
    std::string roomy(text.size() + 2, '#');
    ASSERT_EQ(kggml_llama_chat_template_result(t.get(), roomy.data(), roomy.size(), &n), KGGML_STATUS_OK);
    EXPECT_EQ(roomy, text + std::string("\0#", 2));
}

TEST_F(ChatTemplate, FaultInjectionAndRecursionLimitNeverEscape) {
    auto t = init(model_.get(), "{% macro f(n) %}{{ f(n + 1) }}{% endmacro %}{{ f(0) }}");
    ASSERT_TRUE(t);
    std::string out;
    // Unbounded macro recursion: the engine's depth limit, reported as a template error.
    EXPECT_EQ(apply(t.get(), {user_msg("a")}, out), KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_STRNE(kggml_llama_last_error(), "");
#if defined(KGGML_LLAMA_TEST_HOOKS)
    kggml_llama_test_inject_fault(KGGML_LLAMA_TEST_FAULT_BAD_ALLOC);
    size_t n = 0;
    const std::vector<Msg> msgs{user_msg("a")};
    const auto m = raw(msgs);
    EXPECT_EQ(kggml_llama_chat_template_apply(t.get(), m.data(), 1, 1, -1, nullptr, 0, &n), KGGML_STATUS_OUT_OF_MEMORY);
    kggml_llama_test_inject_fault(KGGML_LLAMA_TEST_FAULT_RUNTIME_ERROR);
    kggml_llama_chat_template * other = nullptr;
    EXPECT_EQ(kggml_llama_chat_template_init(model_.get(), "x", 1, KGGML_LLAMA_CHAT_TEMPLATE_AUTO, &other),
              KGGML_STATUS_NATIVE_FAILURE);
    EXPECT_EQ(other, nullptr);
#endif
}

#if defined(KGGML_LLAMA_TEST_HOOKS)
TEST_F(ChatTemplate, TemplatesAreLiveObjects) {
    const int64_t baseline = kggml_llama_test_live_objects();
    {
        auto a = init(chat_model_.get(), kTinyChatTemplate);
        auto b = init(model_.get(), "chatml");
        ASSERT_TRUE(a);
        ASSERT_TRUE(b);
        EXPECT_EQ(kggml_llama_test_live_objects(), baseline + 2);
        EXPECT_EQ(render(a.get(), {user_msg("x")}), "user x</s>assistant ");
    }
    EXPECT_EQ(kggml_llama_test_live_objects(), baseline);
    // A failed init leaves nothing behind.
    kggml_llama_chat_template * t = nullptr;
    EXPECT_EQ(kggml_llama_chat_template_init(model_.get(), "{% if %}", 8, KGGML_LLAMA_CHAT_TEMPLATE_AUTO, &t),
              KGGML_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(kggml_llama_test_live_objects(), baseline);
}
#endif

// Issue #335: templates that loop too long or build huge values fail with INVALID_ARGUMENT in bounded time, both
// while init probes the template's capabilities and while apply renders it.
namespace {

/// Runaway templates, each guarded by `heavy` so that the init test can run it unguarded and the apply test can let
/// the capability probes of init pass first.
const std::vector<std::pair<const char *, std::string>> & runaway_templates() {
    static const std::vector<std::pair<const char *, std::string>> templates = {
        {"nested range loops", "{% for i in range(100000) %}{% for j in range(100000) %}{% endfor %}{% endfor %}"},
        {"doubling string",
         "{% set ns = namespace(s='x') %}{% for i in range(64) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}"
         "{{ ns.s | length }}"},
        {"doubling list",
         "{% set ns = namespace(l=[1]) %}{% for i in range(64) %}{% set ns.l = ns.l + ns.l %}{% endfor %}"
         "{{ ns.l | length }}"},
        {"accumulating string",
         "{% set ns = namespace(s='') %}{% for i in range(100000000) %}{% set ns.s = ns.s ~ 'x' %}{% endfor %}"
         "{{ ns.s | length }}"},
        {"accumulating list",
         "{% set ns = namespace(l=[]) %}{% for i in range(100000000) %}{% set ns.l = ns.l + [i] %}{% endfor %}"
         "{{ ns.l | length }}"},
        {"string repetition", "{{ ('x' * 10000000000) | length }}"},
        {"empty string repetition", "{{ ('' * 10000000000) | length }}"},
        {"huge range", "{{ range(10000000000) | length }}"},
        {"replace with an empty needle",
         "{% set ns = namespace(s='x' * 1000) %}{% for i in range(8) %}{% set ns.s = ns.s.replace('', ns.s) %}"
         "{% endfor %}{{ ns.s | length }}"},
        {"indent width", "{{ 'a\\nb' | indent(10000000000) | length }}"},
        {"join separator", "{{ range(100000) | join('x' * 100000) | length }}"},
        {"tojson indent", "{{ range(100000) | list | tojson(indent=100000) | length }}"},
        {"macro loop", "{% macro f() %}{% for i in range(1000) %}x{% endfor %}{% endmacro %}"
                       "{% for i in range(1000000) %}{{ f() }}{% endfor %}"},
    };
    return templates;
}

bool budget_error() {
    return std::string(kggml_llama_last_error()).find("execution budget") != std::string::npos;
}

/// True when the last error is the budget's wall-clock deadline (jinja_budget.cpp, timeout_message()), not one of
/// its deterministic limits (steps, bytes, items).
bool deadline_error() {
    return budget_error() && std::string(kggml_llama_last_error()).find("ran longer than") != std::string::npos;
}

// ASan and TSan builds (scripts/ci/native-sanitizers.sh) run the Jinja engine many times slower than the code the
// budget's wall-clock deadline is sized for: google-gemma-4-31B-it's 1000-message render takes ~1.5 s on a desktop
// CPU but more than its 30 s deadline under either sanitizer (#462). The steps / bytes / items limits do not depend
// on the machine and stay checked there; the deadline is checked by the regular builds.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr bool kSanitizedBuild = true;
#elif defined(__has_feature)
#    if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
constexpr bool kSanitizedBuild = true;
#    else
constexpr bool kSanitizedBuild = false;
#    endif
#else
constexpr bool kSanitizedBuild = false;
#endif

constexpr auto kBoundedTime = std::chrono::seconds(60); // the engine's deadline is 10 s; sanitizer builds are slower

} // namespace

TEST_F(ChatTemplate, RunawayTemplatesFailInitWithinTheBudget) {
    for (const auto & [name, body] : runaway_templates()) {
        SCOPED_TRACE(name);
        const auto start = std::chrono::steady_clock::now();
        kggml_llama_chat_template * t = nullptr;
        EXPECT_EQ(
            kggml_llama_chat_template_init(model_.get(), body.data(), body.size(), KGGML_LLAMA_CHAT_TEMPLATE_AUTO, &t),
            KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_EQ(t, nullptr);
        EXPECT_TRUE(budget_error()) << kggml_llama_last_error();
        EXPECT_LT(std::chrono::steady_clock::now() - start, kBoundedTime);
        kggml_llama_chat_template_free(t);
    }
}

TEST_F(ChatTemplate, RunawayTemplatesFailApplyWithinTheBudget) {
    const std::string heavy = R"({"heavy": true})";
    for (const auto & [name, body] : runaway_templates()) {
        SCOPED_TRACE(name);
        auto t = init(model_.get(), "{% if heavy %}" + body + "{% else %}ok{% endif %}");
        ASSERT_TRUE(t);
        EXPECT_EQ(render(t.get(), {user_msg("a")}), "ok");
        const auto start = std::chrono::steady_clock::now();
        const std::vector<Msg> msgs{user_msg("a")};
        const auto m = raw(msgs);
        size_t n = 123;
        EXPECT_EQ(kggml_llama_chat_template_apply(t.get(), m.data(), 1, 1, -1, heavy.data(), heavy.size(), &n),
                  KGGML_STATUS_INVALID_ARGUMENT);
        EXPECT_TRUE(budget_error()) << kggml_llama_last_error();
        EXPECT_EQ(n, 0U);
        // The earlier "ok" is gone: a failed apply leaves an empty result.
        size_t got = 123;
        char buffer[4] = {};
        EXPECT_EQ(kggml_llama_chat_template_result(t.get(), buffer, sizeof buffer, &got), KGGML_STATUS_OK);
        EXPECT_EQ(got, 0U);
        EXPECT_LT(std::chrono::steady_clock::now() - start, kBoundedTime);
        // The budget is per call: the template still renders afterwards.
        EXPECT_EQ(render(t.get(), {user_msg("a")}), "ok");
    }
}

TEST_F(ChatTemplate, BudgetedBuiltinsKeepTheirResults) {
    auto t = init(model_.get(),
                  "{{ 'abcab'.replace('ab', 'X') }}|{{ 'ab'.replace('', '-') }}|{{ 'aaa'.replace('a', 'aa') }}|"
                  "{{ range(5, 0, -2) | join(',') }}|{{ 'x' * 3 }}|{{ 'a\\nb' | indent(2) }}|"
                  "{{ [1, [2]] | tojson(indent=1) }}|{{ range(9223372036854775806, 9223372036854775807, 2) | list }}|"
                  "{{ range(9223372036854775805, 9223372036854775807, 2) | join(',') }}|{{ 'abc'.replace('x', 'yy') }}|"
                  "{{ ['a', 'b'] | join }}");
    ASSERT_TRUE(t);
    EXPECT_EQ(render(t.get(), {user_msg("a")}),
              "XcX|-a-b-|aaaaaa|5,3,1|xxx|a\n  b|[\n 1,\n [\n  2\n ]\n]|9223372036854775806|"
              "9223372036854775805|abc|ab");
}

TEST_F(ChatTemplate, AListBuiltEntryByEntryIsChargedOnce) {
    // append() returns the list it added to. Charged again each time, 3000 entries would count as 4.5 million (#414).
    auto t = init(model_.get(), "{% set l = [] %}{% for i in range(3000) %}{% set _ = l.append(i) %}{% endfor %}"
                                "{{ l | length }}");
    ASSERT_TRUE(t);
    EXPECT_EQ(render(t.get(), {user_msg("a")}), "3000");
}

TEST_F(ChatTemplate, ReferenceTemplatesStayWithinTheBudget) {
    // Every reference template of the llama.cpp submodule, with a long conversation (64 turns of 4 KiB) and a
    // conversation of many short messages (1000 turns: many templates look at every message for every message).
    const auto conversation = [](int turns, size_t length) {
        std::vector<Msg> msgs{system_msg("You are a helpful assistant.")};
        for (int i = 0; i < turns; ++i) {
            const std::string text(length, static_cast<char>('a' + i % 26));
            msgs.push_back(i % 2 == 0 ? user_msg("question " + std::to_string(i) + " " + text)
                                      : assistant_msg("answer " + std::to_string(i) + " " + text));
        }
        return msgs;
    };
    const std::vector<std::vector<Msg>> conversations{
        conversation(64, 4096), conversation(1000, 64), {user_msg("Hello")}};
    // Templates no chat through this API can render, for reasons unrelated to the budget: the text-to-speech ones call
    // helpers only llama-server registers (tts_norm_sub, ...), translategemma requires typed content with language
    // codes. They must still load and fail without hitting the budget.
    static const std::set<std::string> kUnrenderable{
        "MiniMaxAI-MiniMax-Music3-tts.jinja", "Zyphra-ZONOS3-Mini-tts.jinja", "google-translategemma-4b-it.jinja",
        "hexgrad-Kokoro-82M-tts.jinja",       "n4ze3m-tiny-voca-tts.jinja",
    };
    std::vector<std::filesystem::path> files;
    for (const auto & entry : std::filesystem::directory_iterator(KGGML_TEST_TEMPLATES_DIR)) {
        if (entry.path().extension() == ".jinja") files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    ASSERT_GE(files.size(), 80U);
    for (const auto & file : files) {
        SCOPED_TRACE(file.filename().string());
        std::ifstream in(file, std::ios::binary);
        const std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        auto t = init(model_.get(), source);
        ASSERT_TRUE(t);
        size_t rendered = 0;
        for (const auto & msgs : conversations) {
            std::string out;
            // Some reference templates reject a conversation on purpose (raise_exception); none may hit the budget
            // (sanitizer builds: except its wall-clock deadline, see kSanitizedBuild).
            if (apply(t.get(), msgs, out) == KGGML_STATUS_OK) {
                ++rendered;
            } else if (!(kSanitizedBuild && deadline_error())) {
                EXPECT_FALSE(budget_error()) << kggml_llama_last_error();
            }
        }
        if (kUnrenderable.count(file.filename().string()) == 0) {
            EXPECT_GE(rendered, 1U) << "renders no conversation";
        }
    }
}

TEST_F(ChatTemplate, ReasoningCountsAsInputOfTheBudget) {
    auto t =
        init(model_.get(), "{% for m in messages %}{{ m.role }}{% if m.reasoning_content %}{{ m.reasoning_content }}"
                           "{% endif %}{{ m.content }}{% endfor %}");
    ASSERT_TRUE(t);
    const std::string big(size_t{24} << 20U, 'r'); // over the base limit of 64 MiB of produced strings
    auto reasoning = assistant_msg("");
    reasoning.reasoning = big;
    EXPECT_EQ(render(t.get(), {user_msg("a"), assistant_msg(big)}).size(), big.size() + 14);
    EXPECT_EQ(render(t.get(), {user_msg("a"), reasoning}).size(), big.size() + 14);
}

TEST_F(ChatTemplate, ContinuingHasTheBudgetOfEachRender) {
    // More than half of the byte limit per rendering; continuing renders the conversation twice.
    auto t = init(model_.get(), "{% if heavy %}{% for i in range(12) %}{{ '" + std::string(1000, 'x') +
                                    "' * 1000 }}{% endfor %}{% endif %}"
                                    "{% for m in messages %}{{ m.content }};{% endfor %}"
                                    "{% if add_generation_prompt %}A{% endif %}");
    ASSERT_TRUE(t);
    const std::string heavy = R"({"heavy": true})";
    const std::string prompt = render(t.get(), {user_msg("a")}, 1, -1, &heavy);
    EXPECT_EQ(prompt.size(), 12000003U);
    const std::string continued =
        render(t.get(), {user_msg("a"), assistant_msg("sure")}, KGGML_LLAMA_CHAT_GENERATION_CONTINUE, -1, &heavy);
    EXPECT_TRUE(continued == prompt + "sure");
}
