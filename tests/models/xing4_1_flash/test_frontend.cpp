// Host unit tests for XingChen-AGI/Xing4.1-Flash frontend dialect:
// - Cl100k byte-level tokenizer split (exact HF tokenizers parity on official tokenizer.json)
// - Prompt-injected thinking ON (`<_bot><think>\n`) and OFF (`<_bot></think>`)
// - Reasoning/content separation in OutputSession (both modes, streaming, plain text)
// - XingToolCallDecoder (`<param_key>`/`<param_value>`, typed schema args, whitespace
//   preservation avoiding SGLang #60423/#62958, pure-JSON fallback before tag scan avoiding
//   #54900/#63284, omitted/stringified JSON arguments avoiding #59740, name+JSON fallback,
//   quoted tags, Markdown code fences, forced calls, and structured output beside calls)

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/qwen3_5/frontend/xing_output.h"
#include "models/registry.h"
#include "text/structured_output.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer::models::qwen3_5::frontend;
using Json = nlohmann::json;

void require(bool cond, const std::string& msg) {
    if (!cond) { throw std::runtime_error(msg); }
}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open " + path); }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void test_xing_tool_decoder() {
    const std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"query_inventory","parameters":{"type":"object","properties":{"warehouse":{"type":"string"},"min_stock":{"type":"integer"},"include_backorder":{"type":"boolean"},"tags":{"type":"array","items":{"type":"string"}}},"required":["warehouse","min_stock"]}}})",
        R"({"type":"function","function":{"name":"write_snippet","parameters":{"type":"object","properties":{"path":{"type":"string"},"line_number":{"type":"integer"},"content":{"type":"string"}},"required":["path","line_number","content"]}}})",
        R"({"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{}}}})"};
    auto contract = build_tool_call_output_contract(tools, true);

    // 1. Primary <param_key>/<param_value> with typed args + byte-by-byte streaming
    {
        const std::string payload =
            "Checking now.\n"
            "<tool_call>query_inventory"
            "<param_key>warehouse</param_key><param_value>west-2</param_value>"
            "<param_key>min_stock</param_key><param_value>15</param_value>"
            "<param_key>include_backorder</param_key><param_value>true</param_value>"
            "<param_key>tags</param_key><param_value>[\"nvme\", \"gen4\"]</param_value>"
            "</tool_call>"
            "<tool_call>get_time</tool_call>";

        XingToolCallDecoder dec(contract);
        std::string content;
        for (std::size_t i = 0; i < payload.size(); ++i) {
            content += dec.feed(std::string_view(payload).substr(i, 1));
        }
        auto tail = dec.finish(true);
        content += tail.content;
        require(content == "Checking now.\n", "streamed content mismatch: " + content);
        require(tail.tool_calls.size() == 2, "expected 2 tool calls");
        require(tail.tool_calls[0].name == "query_inventory", "tool 0 name mismatch");
        const auto args0 = Json::parse(tail.tool_calls[0].arguments_json);
        require(args0.at("warehouse") == "west-2", "warehouse mismatch");
        require(args0.at("min_stock") == 15, "min_stock type/val mismatch");
        require(args0.at("include_backorder") == true, "include_backorder mismatch");
        require(args0.at("tags") == Json::array({"nvme", "gen4"}), "tags array mismatch");
        require(tail.tool_calls[1].name == "get_time", "tool 1 name mismatch");
        require(Json::parse(tail.tool_calls[1].arguments_json) == Json::object(),
                "zero-arg call must yield empty object");
    }

    // 2. Leading/trailing whitespace & newline preservation (fixes SGLang #60423/#62958)
    {
        const std::string snippet = "    x = 1\n    return x\n";
        const std::string payload =
            "<tool_call>write_snippet"
            "<param_key>path</param_key><param_value>indent.py</param_value>"
            "<param_key>line_number</param_key><param_value>10</param_value>"
            "<param_key>content</param_key><param_value>" +
            snippet +
            "</param_value></tool_call>";
        XingToolCallDecoder dec(contract);
        std::string content = dec.feed(payload);
        auto tail           = dec.finish(true);
        require(content.empty() && tail.content.empty(), "unexpected prose around snippet call");
        require(tail.tool_calls.size() == 1, "expected 1 write_snippet call");
        const auto args = Json::parse(tail.tool_calls[0].arguments_json);
        require(args.at("content").get<std::string>() == snippet,
                "string parameter whitespace stripped! got: " + args.at("content").dump());
        require(args.at("line_number") == 10, "line_number mismatch");
    }

    // 3. Pure-JSON fallback containing literal <param_key> inside string (fixes SGLang #54900/#63284)
    {
        const std::string payload =
            R"(<tool_call>{"name": "write_snippet", "arguments": {"path": "doc.md", "line_number": 1, "content": "Use <param_key>k</param_key><param_value>v</param_value> tags"}}</tool_call>)";
        XingToolCallDecoder dec(contract);
        std::string content = dec.feed(payload);
        auto tail           = dec.finish(true);
        require(content.empty() && tail.content.empty(), "unexpected prose on pure-JSON call");
        require(tail.tool_calls.size() == 1 && tail.tool_calls[0].name == "write_snippet",
                "pure-JSON call with literal <param_key> failed");
        const auto args = Json::parse(tail.tool_calls[0].arguments_json);
        require(args.at("content") == "Use <param_key>k</param_key><param_value>v</param_value> tags",
                "pure-JSON string value corrupted");
    }

    // 4. Pure-JSON omitted arguments & stringified JSON arguments (fixes SGLang #59740)
    {
        const std::string payload =
            R"(<tool_call>{"name": "get_time"}</tool_call>)"
            R"(<tool_call>{"name": "query_inventory", "arguments": "{\"warehouse\": \"east-1\", \"min_stock\": 5}"}</tool_call>)";
        XingToolCallDecoder dec(contract);
        std::string content = dec.feed(payload);
        auto tail           = dec.finish(true);
        require(content.empty() && tail.content.empty(), "unexpected prose on #59740 cases");
        require(tail.tool_calls.size() == 2, "expected 2 pure-JSON calls");
        require(tail.tool_calls[0].name == "get_time" &&
                    Json::parse(tail.tool_calls[0].arguments_json) == Json::object(),
                "omitted arguments leaked outer object: " + tail.tool_calls[0].arguments_json);
        require(tail.tool_calls[1].name == "query_inventory", "stringified args tool name mismatch");
        const auto args1 = Json::parse(tail.tool_calls[1].arguments_json);
        require(args1.at("warehouse") == "east-1" && args1.at("min_stock") == 5,
                "stringified arguments not parsed: " + tail.tool_calls[1].arguments_json);
    }

    // 5. Name + JSON fallback (`NAME{...}`) including literal <param_key> inside JSON
    {
        const std::string payload =
            R"(<tool_call>write_snippet{"path": "a.txt", "line_number": 2, "content": "<param_key>x</param_key>"}</tool_call>)";
        XingToolCallDecoder dec(contract);
        std::string content = dec.feed(payload);
        auto tail           = dec.finish(true);
        require(tail.tool_calls.size() == 1 && tail.tool_calls[0].name == "write_snippet",
                "name+JSON fallback failed");
        const auto args = Json::parse(tail.tool_calls[0].arguments_json);
        require(args.at("content") == "<param_key>x</param_key>", "name+JSON value mismatch");
    }

    // 6. Quoted </tool_call> inside pure-JSON string AND Markdown code fence stays prose
    {
        const std::string fenced =
            "Example:\n```xml\n<tool_call>get_time</tool_call>\n```\n"
            R"(<tool_call>{"name": "write_snippet", "arguments": {"path": "x.md", "line_number": 3, "content": "close </tool_call> tag"}}</tool_call>)";
        XingToolCallDecoder dec(contract);
        std::string content = dec.feed(fenced);
        auto tail           = dec.finish(true);
        content += tail.content;
        require(content.find("```xml\n<tool_call>get_time</tool_call>\n```") != std::string::npos,
                "fenced example was stripped from content");
        require(tail.tool_calls.size() == 1 && tail.tool_calls[0].name == "write_snippet",
                "expected 1 real call after fenced example");
        const auto args = Json::parse(tail.tool_calls[0].arguments_json);
        require(args.at("content") == "close </tool_call> tag",
                "quoted </tool_call> inside JSON failed: " + args.at("content").dump());
    }
}

// Synthetic Xing frontend matching official token roles and chat_template.jinja prompt-injected
// thinking switches (`<_bot><think>\n` vs `<_bot></think>`).
constexpr std::array<std::string_view, 14> kMarkers = {
    "<_start>",     "<_end>",        "<_pad>",         "<_user>",
    "<_bot>",       "<_system>",     "<_sep>",         "<_observation>",
    "<think>",      "</think>",      "<tool_call>",    "</tool_call>",
    "<tool_response>", "</tool_response>"};
constexpr int kSpecialCount = 8;
constexpr int kEndId        = 257; // <_end>

constexpr std::string_view kXingTemplate =
    "{%- if messages[0]['role'] == 'system' %}{%- set sys = messages[0]['content'] %}{%- set loop_messages = messages[1:] %}"
    "{%- else %}{%- set loop_messages = messages %}{%- endif %}"
    "{%- if sys is defined %}{{- '<_system>' + sys }}{%- else %}{{- '<_system>' }}{%- endif %}"
    "{%- for m in loop_messages %}"
    "{%- if m.role == 'user' -%}<_user>{{ m.content }}"
    "{%- elif m.role == 'assistant' -%}<_bot></think>{{ m.content }}<_end>\n"
    "{%- elif m.role == 'tool' -%}<_observation><tool_response>{{ m.content }}</tool_response>"
    "{%- endif -%}{%- endfor %}"
    "{%- if add_generation_prompt -%}<_bot>{{- '</think>' if (enable_thinking is defined and not enable_thinking) else '<think>\n' -}}{%- endif -%}";

std::string byte_level_symbol(int byte) {
    const auto printable = [](int b) {
        return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    };
    int code = byte;
    if (!printable(byte)) {
        code = 256;
        for (int b = 0; b < byte; ++b) { code += printable(b) ? 0 : 1; }
    }
    if (code < 128) { return {static_cast<char>(code)}; }
    return {static_cast<char>(0xC0 | (code >> 6)), static_cast<char>(0x80 | (code & 63))};
}

ninfer::models::qwen3_5::Frontend synthetic_xing_frontend() {
    Json vocab = Json::object();
    Json added = Json::array();
    for (int byte = 0; byte < 256; ++byte) { vocab[byte_level_symbol(byte)] = byte; }
    for (int i = 0; i < int(kMarkers.size()); ++i) {
        const bool is_special = i < kSpecialCount;
        if (is_special) { vocab[std::string(kMarkers[i])] = 256 + i; }
        added.push_back({{"id", 256 + i},
                         {"content", std::string(kMarkers[i])},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", !is_special},
                         {"special", is_special}});
    }
    const std::string tokenizer = Json{
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array({{{"type", "Split"},
                         {"pattern",
                          {{"Regex",
                            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}},
                         {"behavior", "Isolated"},
                         {"invert", false}},
                        {{"type", "ByteLevel"},
                         {"add_prefix_space", false},
                         {"trim_offsets", true},
                         {"use_regex", false}}})}}},
        {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
        {"post_processor", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", false}, {"use_regex", true}}},
        {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
        {"added_tokens", added}}.dump();
    const std::string config     = Json{{"tokenizer_class", "TokenizersBackend"}, {"eos_token", "<_end>"}}.dump();
    const std::string generation = Json{{"eos_token_id", kEndId}, {"temperature", 0.8}, {"top_p", 0.95}}.dump();

    ninfer::models::qwen3_5::FrontendResources resources{.tokenizer_json         = tokenizer,
                                                         .tokenizer_config_json  = config,
                                                         .chat_template_jinja    = kXingTemplate,
                                                         .generation_config_json = generation};
    resources.tokenizer =
        std::make_shared<const Tokenizer>(TokenizerResources{tokenizer, config, generation});
    resources.public_token_count = static_cast<std::uint32_t>(resources.tokenizer->vocab_size());
    ninfer::models::qwen3_5::FrontendOptions options;
    options.architecture   = ninfer::models::Architecture::Xing4_1Flash;
    options.vision_enabled = false;
    options.max_context    = std::numeric_limits<std::uint32_t>::max();
    return ninfer::models::qwen3_5::make_frontend(resources, options);
}

std::vector<ninfer::TokenId> tokens_of(std::string_view text) {
    std::vector<ninfer::TokenId> out;
    while (!text.empty()) {
        int id             = static_cast<unsigned char>(text.front());
        std::size_t length = 1;
        for (std::size_t i = 0; i < kMarkers.size(); ++i) {
            if (text.starts_with(kMarkers[i])) {
                id     = 256 + int(i);
                length = kMarkers[i].size();
            }
        }
        out.push_back(id);
        text.remove_prefix(length);
    }
    return out;
}

void test_xing_reasoning_modes() {
    const auto frontend = synthetic_xing_frontend();

    // Mode 1: enable_thinking=true (default) -> starts_in_reasoning=true, splits at </think>
    {
        ninfer::PromptInput input;
        input.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "2+2?"}}});
        const auto prepared = frontend.prepare(std::move(input));
        require(prepared.summary().starts_in_reasoning, "default thinking ON must start in reasoning");
        auto session = frontend.make_output_session(prepared, {});
        (void)session.preview_model(tokens_of("compute 2+2=4</think>The answer is 4.<_end>"), 256,
                                    ninfer::FinishReason::OutputLimit);
        std::string reasoning, content;
        for (const auto& delta : session.commit_preview()) {
            (delta.channel == ninfer::OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        require(reasoning == "compute 2+2=4", "thinking ON reasoning mismatch: [" + reasoning + "]");
        require(content == "The answer is 4.", "thinking ON content mismatch: [" + content + "]");
    }

    // Mode 2: enable_thinking=false -> starts_in_reasoning=false, pure content without </think>
    {
        ninfer::PromptInput input;
        input.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "2+2?"}}});
        input.options.enable_thinking = false;
        const auto prepared = frontend.prepare(std::move(input));
        require(!prepared.summary().starts_in_reasoning, "thinking OFF must NOT start in reasoning");
        auto session = frontend.make_output_session(prepared, {});
        (void)session.preview_model(tokens_of("4<_end>"), 256, ninfer::FinishReason::OutputLimit);
        std::string reasoning, content;
        for (const auto& delta : session.commit_preview()) {
            (delta.channel == ninfer::OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        require(reasoning.empty(), "thinking OFF must produce empty reasoning: [" + reasoning + "]");
        require(content == "4", "thinking OFF content mismatch: [" + content + "]");
    }

    // Mode 3: thinking ON + tool call immediately after </think>
    {
        ninfer::PromptInput input;
        input.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Weather?"}}});
        input.options.enable_thinking = true;
        input.options.tool_jsons.push_back(
            R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}})");
        const auto prepared = frontend.prepare(std::move(input));
        require(prepared.summary().starts_in_reasoning, "thinking ON + tools starts in reasoning");
        auto session = frontend.make_output_session(prepared, {});
        (void)session.preview_model(
            tokens_of("need weather</think><tool_call>get_weather<param_key>city</param_key><param_value>Oslo</param_value><param_key>days</param_key><param_value>3</param_value></tool_call><_end>"),
            256, ninfer::FinishReason::OutputLimit);
        std::string reasoning, content;
        for (const auto& delta : session.commit_preview()) {
            (delta.channel == ninfer::OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        const auto calls = session.take_tool_calls();
        require(reasoning == "need weather", "reasoning before tool call mismatch: [" + reasoning + "]");
        require(content.empty(), "unexpected visible content: [" + content + "]");
        require(calls.size() == 1 && calls[0].name == "get_weather", "expected get_weather call");
        const auto args = Json::parse(calls[0].arguments_json);
        require(args.at("city") == "Oslo" && args.at("days") == 3, "tool call args mismatch");
    }

    // Mode 4: Plain text mode passes tokens verbatim
    {
        auto session = frontend.make_output_session(
            frontend.prepare_tokens({'H', 'i'}), {}, ninfer::OutputOptions{.plain_text = true});
        std::string text;
        for (const ninfer::TokenId token : tokens_of("plan</think>OK")) {
            (void)session.preview_model(std::span(&token, 1), 256, ninfer::FinishReason::OutputLimit);
            for (const ninfer::OutputDelta& delta : session.commit_preview()) {
                text += delta.channel == ninfer::OutputChannel::Content ? delta.text : "!";
            }
        }
        require(text == "plan</think>OK", "plain text mismatch: [" + text + "]");
    }
}

// Optional live verification against official Xing4.1-Flash tokenizer.json + chat_template.jinja +
// golden HF tokenizers/jinja2 vectors when passed via argv[1].
void test_official_xing_assets(const std::string& dir) {
    const std::string tok_json  = read_text_file(dir + "/tokenizer.json");
    const std::string tok_cfg   = read_text_file(dir + "/tokenizer_config.json");
    const std::string gen_cfg   = read_text_file(dir + "/generation_config.json");
    const std::string tmpl_src  = read_text_file(dir + "/chat_template.jinja");
    const auto golden           = Json::parse(read_text_file(dir + "/golden_frontend_vectors.json"));

    auto tokenizer = std::make_shared<const Tokenizer>(TokenizerResources{tok_json, tok_cfg, gen_cfg});
    require(tokenizer->vocab_size() == 131072, "official Xing vocab size must be 131072");

    // Verify 100% bit-for-bit token ID parity with official HF tokenizers
    for (const auto& vec : golden.at("tokenizer_vectors")) {
        const std::string text     = vec.at("text").get<std::string>();
        const auto expected_ids    = vec.at("ids").get<std::vector<int>>();
        const auto actual_ids      = tokenizer->encode(text);
        if (actual_ids != expected_ids) {
            throw std::runtime_error("tokenizer parity mismatch on: " + text);
        }
    }

    // Verify official chat_template.jinja through full Frontend (thinking ON/OFF + tools + tool_response)
    ninfer::models::qwen3_5::FrontendResources resources{.tokenizer_json         = tok_json,
                                                         .tokenizer_config_json  = tok_cfg,
                                                         .chat_template_jinja    = tmpl_src,
                                                         .generation_config_json = gen_cfg,
                                                         .tokenizer              = tokenizer,
                                                         .public_token_count     = 131072};
    ninfer::models::qwen3_5::FrontendOptions options;
    options.architecture   = ninfer::models::Architecture::Xing4_1Flash;
    options.vision_enabled = false;
    options.max_context    = 131072;
    const auto frontend    = ninfer::models::qwen3_5::make_frontend(resources, options);

    // Check thinking ON
    {
        ninfer::PromptInput input;
        input.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Hi"}}});
        const auto p = frontend.prepare(std::move(input));
        require(p.summary().starts_in_reasoning, "official template thinking ON starts_in_reasoning");
        const auto expected = golden.at("template_vectors_trim").at("think_on").at("ids").get<std::vector<int>>();
        const std::vector<int> actual(p.token_ids().begin(), p.token_ids().end());
        require(actual == expected, "official template think_on token IDs mismatch");
    }

    // Check thinking OFF
    {
        ninfer::PromptInput input;
        input.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Hi"}}});
        input.options.enable_thinking = false;
        const auto p = frontend.prepare(std::move(input));
        require(!p.summary().starts_in_reasoning, "official template thinking OFF must not start in reasoning");
        const auto expected = golden.at("template_vectors_trim").at("think_off").at("ids").get<std::vector<int>>();
        const std::vector<int> actual(p.token_ids().begin(), p.token_ids().end());
        require(actual == expected, "official template think_off token IDs mismatch");
    }

    // Check multi-turn tool call + <tool_response>
    {
        ninfer::PromptInput input;
        input.messages.push_back(
            {.role  = ninfer::ChatRole::System,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Sys."}}});
        input.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "Check Oslo"}}});
        input.messages.push_back(
            {.role              = ninfer::ChatRole::Assistant,
             .parts             = {},
             .reasoning_content = "Call weather.",
             .tool_calls        = {{.id             = "c1",
                                    .name           = "get_weather",
                                    .arguments_json = R"({"city":"Oslo","days":3})"}}});
        input.messages.push_back(
            {.role         = ninfer::ChatRole::Tool,
             .parts        = {{.kind = ninfer::MessagePartKind::Text, .text = R"({"temp_c": 2})"}},
             .tool_call_id = "c1"});
        input.options.tool_jsons.push_back(
            R"({"type":"function","function":{"name":"get_weather","description":"Get weather.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}})");
        const auto p = frontend.prepare(std::move(input));
        require(p.summary().starts_in_reasoning, "multi-turn tool prompt starts in reasoning");
        const auto expected =
            golden.at("template_vectors_trim").at("multi_turn_tool").at("ids").get<std::vector<int>>();
        const std::vector<int> actual(p.token_ids().begin(), p.token_ids().end());
        require(actual == expected, "official template multi_turn_tool token IDs mismatch");
    }

    std::cout << "official_xing_assets_parity: PASS\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_xing_tool_decoder();
        test_xing_reasoning_modes();
        if (argc > 1) { test_official_xing_assets(argv[1]); }
        std::cout << "xing4_1_flash_frontend_test: PASS\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
