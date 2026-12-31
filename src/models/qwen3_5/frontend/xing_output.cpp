// Adapted from src/models/qwen3_5/frontend/flint_output.cpp and hy4_output.cpp
// (ninfer-fleet-combined @ 854fc8542, Apache-2.0) and XingChen-AGI/xing4-vllm-plugin
// (9fe0ff097, parsers/tool_call.py, Apache-2.0) / SGLang xing4_0_detector.py (91fe6a23, Apache-2.0).

#include "models/qwen3_5/frontend/xing_output.h"

#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "text/exact_json.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Json = nlohmann::ordered_json;

std::int32_t single_token(const Tokenizer& tokenizer, std::string_view text) {
    const std::vector<int> ids = tokenizer.encode(text);
    return ids.size() == 1 ? ids.front() : -1;
}

void skip_space(std::string_view text, std::size_t& at) {
    while (at < text.size() && std::isspace(static_cast<unsigned char>(text[at])) != 0) { ++at; }
}

std::string_view trim_space(std::string_view text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
        text.remove_prefix(1);
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
        text.remove_suffix(1);
    }
    return text;
}

// The text between `open` at `at` and the next `close`, moving `at` past the close.
bool take_tagged(std::string_view text, std::size_t& at, std::string_view open,
                 std::string_view close, std::string_view& out) {
    skip_space(text, at);
    if (!text.substr(at).starts_with(open)) { return false; }
    const std::size_t begin = at + open.size();
    const std::size_t end   = text.find(close, begin);
    if (end == std::string_view::npos) { return false; }
    out = text.substr(begin, end - begin);
    at  = end + close.size();
    return true;
}

constexpr std::array kCallOpens{kXingCallOpen};
constexpr std::array kValueOpens{kXingValueOpen};
constexpr std::array kBeforeValues{kXingKeyClose};
constexpr std::array kValueCloses{kXingValueClose};
constexpr std::array kNextArguments{kXingKeyOpen};
constexpr ArgumentValueTags kValueTags{.open       = kValueOpens,
                                       .before     = kBeforeValues,
                                       .close      = kValueCloses,
                                       .next       = kNextArguments,
                                       .call_close = {},
                                       .call_open  = kCallOpens};

// Extracts a JSON object of arguments from an `"arguments"` or `"parameters"` field, handling:
// - direct JSON object
// - JSON-stringified object (fixes SGLang #59740)
// - null / omitted arguments -> empty `{}` (never leaking outer `{"name": ...}`, fixes #59740)
// Returns false only if an explicit arguments field is malformed / non-object.
bool extract_json_arguments_field(const Json& obj, Json& args_out) {
    const Json* raw = nullptr;
    if (obj.contains("arguments")) {
        raw = &obj.at("arguments");
    } else if (obj.contains("parameters")) {
        raw = &obj.at("parameters");
    } else {
        args_out = Json::object();
        return true;
    }
    if (raw->is_null()) {
        args_out = Json::object();
        return true;
    }
    if (raw->is_object()) {
        args_out = *raw;
        return true;
    }
    if (raw->is_string()) {
        const std::string_view text = trim_space(raw->get_ref<const std::string&>());
        if (text.empty()) {
            args_out = Json::object();
            return true;
        }
        Json parsed = Json::parse(text.begin(), text.end(), nullptr, false);
        if (!parsed.is_discarded() && parsed.is_object()) {
            args_out = std::move(parsed);
            return true;
        }
        return false;
    }
    return false;
}

// Whether `text` (starting with `{`) looks like a truncated JSON object whose string value may
// have quoted `</tool_call>` before closing.
bool is_open_json_object(std::string_view text) {
    if (text.empty() || text.front() != '{') { return false; }
    CallJson cj;
    for (const char byte : text) {
        if (cj.take(byte)) { return false; }
    }
    return cj.open();
}

// Attempts to parse a pure-JSON call (`{"name": "...", "arguments": {...}}`) BEFORE scanning for
// `<param_key>` tags, preventing literal `<param_key>` substrings inside JSON string values from
// hijacking the parser (fixes SGLang #54900/#63284).
// Returns:
//   Read      — valid pure-JSON tool call parsed into `out`
//   Open      — starts with `{` and looks truncated inside an open JSON object (may quote `</tool_call>`)
//   Malformed — either not pure-JSON or invalid pure-JSON (caller decides whether to fall through)
CallBlockState try_parse_pure_json_call(std::string_view region, std::string_view forced,
                                        const ToolCallOutputContract& contract,
                                        CallReading reading, GeneratedToolCall& out,
                                        bool& matched_json_prefix) {
    const std::string_view trimmed = trim_space(region);
    matched_json_prefix            = !trimmed.empty() && trimmed.front() == '{';
    if (!matched_json_prefix) { return CallBlockState::Malformed; }

    Json parsed = Json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
    if (parsed.is_discarded()) {
        if (reading.end == CallTextEnd::Block && reading.values == ValueReading::Json &&
            is_open_json_object(trimmed)) {
            return CallBlockState::Open;
        }
        return CallBlockState::Malformed;
    }
    if (!parsed.is_object() || !parsed.contains("name") || !parsed.at("name").is_string()) {
        return CallBlockState::Malformed;
    }
    const std::string_view name = trim_space(parsed.at("name").get_ref<const std::string&>());
    if (name.empty() || (!forced.empty() && name != forced)) { return CallBlockState::Malformed; }
    if (contract.enforce_declared_names && declared_tool(name, &contract) == nullptr) {
        return CallBlockState::Malformed;
    }
    Json args_obj;
    if (!extract_json_arguments_field(parsed, args_obj)) { return CallBlockState::Malformed; }
    out = GeneratedToolCall{.name           = std::string(declared_tool_name(name, contract)),
                            .arguments_json = args_obj.dump()};
    return CallBlockState::Read;
}

// One call at `at`, moving `at` to the end of the region or to the next call's opener.
// Supports both primary `<param_key>/<param_value>` syntax and `NAME{...}` fallback.
CallBlockState parse_one_call(std::string_view region, std::size_t& at, std::string_view forced,
                              bool later, const ToolCallOutputContract& contract,
                              CallReading reading, GeneratedToolCall& out,
                              ToolCallParseDiagnostics& diagnostics) {
    const std::size_t next_key  = region.find(kXingKeyOpen, at);
    const std::size_t next_call = region.find(kXingCallOpen, at);
    const std::size_t next_brace = region.find('{', at);
    const std::size_t call_limit = std::min(next_call, region.size());

    // Name + JSON fallback (`NAME{...}`), only when `{` precedes any `<param_key>` and `<tool_call>`.
    if (next_brace != std::string_view::npos && next_brace < call_limit &&
        (next_key == std::string_view::npos || next_brace < next_key)) {
        const std::string_view candidate = trim_space(region.substr(at, next_brace - at));
        if (!candidate.empty() && candidate.find('<') == std::string_view::npos &&
            (forced.empty() || candidate == forced)) {
            const std::string_view json_slice =
                trim_space(region.substr(next_brace, call_limit - next_brace));
            Json parsed = Json::parse(json_slice.begin(), json_slice.end(), nullptr, false);
            if (!parsed.is_discarded() && parsed.is_object()) {
                if (contract.enforce_declared_names &&
                    declared_tool(candidate, &contract) == nullptr) {
                    return CallBlockState::Malformed;
                }
                const auto* tool = declared_tool(candidate, &contract);
                Json args_obj;
                // Unwrap {"arguments": {...}} only when it is the sole wrapper and not a declared param.
                const bool declares_arguments =
                    tool != nullptr &&
                    std::any_of(tool->parameters.begin(), tool->parameters.end(),
                                [](const auto& p) { return p.name == "arguments"; });
                if (!declares_arguments && parsed.size() == 1 && parsed.contains("arguments")) {
                    if (!extract_json_arguments_field(parsed, args_obj)) {
                        return CallBlockState::Malformed;
                    }
                } else {
                    args_obj = std::move(parsed);
                }
                out = GeneratedToolCall{
                    .name           = std::string(declared_tool_name(candidate, contract)),
                    .arguments_json = args_obj.dump()};
                at = call_limit;
                return CallBlockState::Read;
            }
            if (reading.end == CallTextEnd::Block && reading.values == ValueReading::Json &&
                is_open_json_object(json_slice)) {
                return CallBlockState::Open;
            }
        }
    }

    // Primary Xing tag-based format: `NAME<param_key>K</param_key><param_value>V</param_value>...`
    // (or zero-arg `NAME`). Adapted directly from flint_output.cpp.
    const std::size_t name_end = std::min({next_key, next_call, region.size()});
    std::string_view name      = trim_space(region.substr(at, name_end - at));
    at                         = name_end;
    if (name.empty() || name.find('<') != std::string_view::npos ||
        (!forced.empty() && name != forced)) {
        return CallBlockState::Malformed;
    }
    const auto* tool = declared_tool(name, &contract);
    if (contract.enforce_declared_names && tool == nullptr) { return CallBlockState::Malformed; }
    bool repaired = false;
    bool json     = true; // no value is open to doubt (ends_without_tag)
    std::vector<std::pair<std::string_view, std::string_view>> arguments;
    for (;;) {
        skip_space(region, at);
        const auto whole = [&] {
            return has_required_arguments(tool, [&](std::string_view parameter) {
                return std::any_of(arguments.begin(), arguments.end(), [&](const auto& argument) {
                    return argument.first == parameter;
                });
            });
        };
        if (at == region.size()) {
            if (later && reading.end != CallTextEnd::Block && !whole()) {
                return CallBlockState::Malformed;
            }
            break;
        }
        if (ends_without_tag(region, at, kValueTags, reading, json) && whole()) {
            repaired = true;
            break;
        }
        std::string_view raw_key;
        if (!take_tagged(region, at, kXingKeyOpen, kXingKeyClose, raw_key)) {
            return CallBlockState::Malformed;
        }
        const std::string_view key = trim_space(raw_key);
        if (key.empty()) { return CallBlockState::Malformed; }
        skip_space(region, at);
        if (!region.substr(at).starts_with(kXingValueOpen)) { return CallBlockState::Malformed; }
        at += kXingValueOpen.size();
        const auto end = find_argument_value_end(region, at, kValueTags, reading,
                                                 declared_json_forms(tool, key));
        if (!end) { return CallBlockState::Open; }
        // Preserve raw value bytes verbatim (NO whitespace stripping — fixes SGLang #60423/#62958).
        arguments.emplace_back(key, region.substr(at, end->at - at));
        at       = end->at + end->closer;
        repaired = repaired || end->closer == 0;
        json     = end->json;
    }
    if (repaired) { count_repaired_call(diagnostics); }
    out = normalize_untyped_tool_call(name, arguments, contract, diagnostics);
    return CallBlockState::Read;
}

Json whitespace_format() { return Json{{"type", "regex"}, {"pattern", "[ \\t\\r\\n]{0,8}"}}; }

Json literal(std::string_view text) { return Json{{"type", "const_string"}, {"value", text}}; }

Json sequence(Json::array_t elements) {
    return Json{{"type", "sequence"}, {"elements", std::move(elements)}};
}

Json argument_format(const ToolCallOutputContract::Parameter& parameter, bool key_opened) {
    if (parameter.name.empty() || parameter.name.find('<') != std::string::npos) {
        throw std::invalid_argument("tool parameter cannot be represented in Xing markup");
    }
    const Json value{{"type", "any_text"},
                     {"excludes", Json::array({kXingValueClose, kXingValueOpen, kXingKeyOpen,
                                               kXingCallClose})}};
    return sequence({literal((key_opened ? std::string() : std::string(kXingKeyOpen)) +
                             parameter.name + std::string(kXingKeyClose)),
                     whitespace_format(), literal(kXingValueOpen), value, literal(kXingValueClose),
                     whitespace_format()});
}

Json::array_t call_after_name(const ToolCallOutputContract::Tool& tool, bool key_opened = false) {
    if (!tool.unambiguous) {
        throw std::invalid_argument("structured output requires unambiguous tool definitions");
    }
    const auto arguments_from = [&](std::size_t first) {
        Json::array_t arguments;
        for (std::size_t i = first; i < tool.parameters.size(); ++i) {
            arguments.push_back(Json{{"type", "optional"},
                                     {"content", argument_format(tool.parameters[i], false)}});
        }
        return arguments;
    };
    Json::array_t elements;
    if (key_opened) {
        Json::array_t starts;
        for (std::size_t i = 0; i < tool.parameters.size(); ++i) {
            Json::array_t start = {argument_format(tool.parameters[i], true)};
            for (Json& argument : arguments_from(i + 1)) { start.push_back(std::move(argument)); }
            starts.push_back(sequence(std::move(start)));
        }
        if (starts.empty()) {
            throw std::invalid_argument("a tool requires a parameter that it does not declare");
        }
        elements.push_back(Json{{"type", "or"}, {"elements", std::move(starts)}});
    } else {
        elements.push_back(whitespace_format());
        for (Json& argument : arguments_from(0)) { elements.push_back(std::move(argument)); }
    }
    elements.push_back(literal(kXingCallClose));
    elements.push_back(whitespace_format());
    return elements;
}

} // namespace

std::string xing_structured_tool_call_format(const ToolCallOutputContract& contract) {
    if (contract.tools.empty()) { return {}; }
    Json::array_t alternatives;
    for (const auto& tool : contract.tools) {
        Json::array_t call = {literal(std::string(kXingCallOpen) + tool.name)};
        for (Json& element : call_after_name(tool)) { call.push_back(std::move(element)); }
        alternatives.push_back(sequence(std::move(call)));
    }
    const Json call{{"type", "or"}, {"elements", std::move(alternatives)}};
    Json::array_t elements;
    if (contract.forced_tool_name.empty()) {
        elements = {whitespace_format(), Json{{"type", "plus"}, {"content", call}}};
    } else {
        elements = call_after_name(forced_tool(contract), forced_call_opens_argument(contract));
        elements.push_back(Json{{"type", "star"}, {"content", call}});
    }
    return sequence(std::move(elements)).dump();
}

XingMarkers XingMarkers::from(const Tokenizer& tokenizer) {
    XingMarkers out;
    out.think_open  = single_token(tokenizer, kXingThinkOpen);
    out.think_close = single_token(tokenizer, kXingThinkClose);
    out.call_open   = single_token(tokenizer, kXingCallOpen);
    return out;
}

CallBlockState parse_xing_calls(std::string_view region, std::string_view forced,
                                const ToolCallOutputContract& contract, CallReading reading,
                                std::vector<GeneratedToolCall>& out,
                                ToolCallParseDiagnostics& diagnostics) {
    // Check pure-JSON first (when not seeded with a forced name) so literal `<param_key>` inside a
    // JSON string value is never misinterpreted as tag-based syntax (SGLang #54900/#63284).
    if (forced.empty()) {
        bool matched_json_prefix = false;
        GeneratedToolCall json_call;
        const CallBlockState json_state = try_parse_pure_json_call(
            region, forced, contract, reading, json_call, matched_json_prefix);
        if (json_state == CallBlockState::Read) {
            ++diagnostics.structured_call_count;
            out.push_back(std::move(json_call));
            return CallBlockState::Read;
        }
        if (json_state == CallBlockState::Open) { return CallBlockState::Open; }
        if (matched_json_prefix) { return CallBlockState::Malformed; }
    }

    std::vector<GeneratedToolCall> calls;
    ToolCallParseDiagnostics counted = diagnostics;
    std::size_t at                   = 0;
    for (;;) {
        GeneratedToolCall call;
        const CallBlockState state =
            parse_one_call(region, at, calls.empty() ? forced : std::string_view{}, !calls.empty(),
                           contract, reading, call, counted);
        if (state != CallBlockState::Read) { return state; }
        calls.push_back(std::move(call));
        if (at == region.size()) { break; }
        at += kXingCallOpen.size();
    }
    diagnostics = counted;
    diagnostics.structured_call_count += static_cast<std::uint32_t>(calls.size());
    for (auto& call : calls) { out.push_back(std::move(call)); }
    return CallBlockState::Read;
}

XingToolCallDecoder::XingToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract)
    : contract_(std::move(contract)) {
    if (contract_ == nullptr || contract_->forced_tool_name.empty()) { return; }
    region_ = contract_->forced_tool_name;
    if (forced_call_opens_argument(*contract_)) { region_.append(kXingKeyOpen); }
    seeded_bytes_            = region_.size();
    in_call_                 = true;
    diagnostics_.marker_seen = true;
}

std::string_view XingToolCallDecoder::forced_name() const noexcept {
    return seeded_bytes_ != 0 ? std::string_view(contract_->forced_tool_name) : std::string_view{};
}

CallBlockState XingToolCallDecoder::read_region(CallReading reading) {
    return parse_xing_calls(region_, forced_name(), *contract_, reading, calls_, diagnostics_);
}

std::string XingToolCallDecoder::feed(std::string_view text) {
    std::string published;
    pending_.append(text);
    for (;;) {
        if (!in_call_) {
            if (text_.take_opener(pending_, kCallOpens, {published, calls_, diagnostics_})
                    .empty()) {
                return published;
            }
            in_call_                 = true;
            diagnostics_.marker_seen = true;
            region_.clear();
            seeded_bytes_ = 0;
        }
        const std::size_t close = pending_.find(kXingCallClose);
        if (close == std::string_view::npos) {
            const std::size_t hold = partial_suffix(pending_, kXingCallClose);
            region_.append(pending_, 0, pending_.size() - hold);
            pending_.erase(0, pending_.size() - hold);
            return published;
        }
        region_.append(pending_, 0, close);
        pending_.erase(0, close + kXingCallClose.size());
        const bool cut_short =
            values_ == ValueReading::First && text_.cuts_value(region_, pending_, kValueTags.close);
        const CallBlockState state =
            cut_short ? CallBlockState::Malformed : read_region({values_, CallTextEnd::Block});
        if (state == CallBlockState::Open && values_ != ValueReading::First) {
            region_.append(kXingCallClose);
            holds_close_ = true;
            continue;
        }
        in_call_     = false;
        holds_close_ = false;
        text_.close_call(state == CallBlockState::Read,
                         std::string_view(region_).substr(seeded_bytes_), kXingCallClose, pending_,
                         {published, calls_, diagnostics_});
        region_.clear();
        seeded_bytes_ = 0;
    }
}

XingToolCallDecoder::Terminal XingToolCallDecoder::finish(bool ended_by_model) {
    Terminal out;
    if (in_call_) {
        region_.append(std::exchange(pending_, {}));
        const auto read_unclosed = [&](ValueReading values) {
            return ended_by_model &&
                   read_region({values, CallTextEnd::Message}) == CallBlockState::Read;
        };
        const auto read_again = [&](ValueReading values) {
            const std::string text = region_.substr(seeded_bytes_);
            region_.resize(seeded_bytes_);
            holds_close_ = false;
            values_      = values;
            out.content.append(feed(text));
            if (in_call_) { region_.append(std::exchange(pending_, {})); }
        };
        bool read = read_unclosed(ValueReading::Json);
        if (!read) {
            if (holds_close_) { read_again(ValueReading::Arguments); }
            read = !in_call_ || read_unclosed(ValueReading::Arguments);
        }
        if (!read && holds_close_ && ended_by_model) { read_again(ValueReading::First); }
        read =
            read || !in_call_ ||
            (ended_by_model && !text_.holds_opener(region_) && read_unclosed(ValueReading::First));
        if (in_call_ &&
            text_.finish_call(read, std::string_view(region_).substr(seeded_bytes_), ended_by_model,
                              {out.content, calls_, diagnostics_}) &&
            seeded_bytes_ != 0) {
            diagnostics_.forced_call_closed = true;
        }
    }
    if (!in_call_) {
        text_.finish_text(pending_, ended_by_model, {out.content, calls_, diagnostics_});
    }
    pending_.clear();
    region_.clear();
    seeded_bytes_   = 0;
    in_call_        = false;
    holds_close_    = false;
    values_         = ValueReading::Json;
    out.tool_calls  = std::move(calls_);
    out.diagnostics = diagnostics_;
    return out;
}

} // namespace ninfer::models::qwen3_5::frontend
