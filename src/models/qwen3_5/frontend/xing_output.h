#pragma once

// XingChen-AGI Xing4.1-Flash output dialect in the shared frontend:
// - Reasoning: chat_template.jinja opens `<_bot><think>\n` when thinking is enabled (default),
//   and `<_bot></think>` when `enable_thinking=false`. The model does not emit the opening
//   `<think>` token; in thinking mode it emits reasoning tokens followed by single token
//   `</think>` (id 131001) and then visible content / tool calls. In non-thinking mode it emits
//   pure content / tool calls with no `</think>` token.
// - Tool calls: primary tag-based format
//     `<tool_call>NAME<param_key>KEY</param_key><param_value>VALUE</param_value>...</tool_call>`
//   with pure-JSON (`<tool_call>{"name":..., "arguments":...}</tool_call>`) and name+JSON
//   (`<tool_call>NAME{...}</tool_call>`) fallbacks per official XingChen-AGI/xing4-vllm-plugin
//   (commit 9fe0ff097, parsers/tool_call.py) and SGLang xing4_0_detector.py (commit 91fe6a23).
// - Adapted from FlintToolCallDecoder (flint_output.h, ninfer-fleet-combined @ 854fc8542) and
//   Hy4 structured format (hy4_output.h, 854fc8542). Preserves raw leading/trailing whitespace in
//   string-typed arguments (avoiding SGLang #60423/#62958), checks pure-JSON before scanning for
//   `<param_key>` (avoiding #54900/#63284), and handles omitted or JSON-stringified `"arguments"`
//   cleanly (avoiding #59740).

#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "ninfer/request.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

class Tokenizer;
enum class CallBlockState : std::uint8_t;

// Reasoning and tool-call markers as single tokens of Xing4.1-Flash's vocabulary; -1 if absent.
struct XingMarkers {
    std::int32_t think_open  = -1; // <think> (id 131000)
    std::int32_t think_close = -1; // </think> (id 131001)
    std::int32_t call_open   = -1; // <tool_call> (id 131002)

    [[nodiscard]] static XingMarkers from(const Tokenizer& tokenizer);
};

inline constexpr std::string_view kXingThinkOpen  = "<think>";
inline constexpr std::string_view kXingThinkClose = "</think>";
inline constexpr std::string_view kXingCallOpen   = "<tool_call>";
inline constexpr std::string_view kXingCallClose  = "</tool_call>";
inline constexpr std::string_view kXingKeyOpen    = "<param_key>";
inline constexpr std::string_view kXingKeyClose   = "</param_key>";
inline constexpr std::string_view kXingValueOpen  = "<param_value>";
inline constexpr std::string_view kXingValueClose = "</param_value>";

// Structured-output alternative format for Xing tool calls (XGrammar structural tag), adapted from
// hy4_structured_tool_call_format.
[[nodiscard]] std::string xing_structured_tool_call_format(const ToolCallOutputContract& contract);

// Pulls Xing tool calls out of the content stream: text outside calls is published incrementally
// (a possible opener's prefix is held back), each complete call becomes a structured call whose
// arguments are normalized against the declared schema (strings preserve exact whitespace).
// Unreadable or unterminated calls return to content at finish().
class XingToolCallDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    explicit XingToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract);

    [[nodiscard]] std::string feed(std::string_view text);
    [[nodiscard]] Terminal finish(bool ended_by_model);

private:
    [[nodiscard]] std::string_view forced_name() const noexcept;
    [[nodiscard]] CallBlockState read_region(CallReading reading);

    std::shared_ptr<const ToolCallOutputContract> contract_;
    CallText text_;
    std::string pending_;
    std::string region_;
    std::size_t seeded_bytes_ = 0;
    bool in_call_             = false;
    bool holds_close_         = false;
    ValueReading values_      = ValueReading::Json;
    std::vector<GeneratedToolCall> calls_;
    ToolCallParseDiagnostics diagnostics_;
};

// Parses the body between `<tool_call>` and `</tool_call>` into structured calls appended to `out`.
// Supports pure-JSON (`{"name":...,"arguments":...}`), tag-based (`NAME<param_key>...`), and
// name+JSON (`NAME{...}`).
[[nodiscard]] CallBlockState parse_xing_calls(std::string_view region, std::string_view forced,
                                              const ToolCallOutputContract& contract,
                                              CallReading reading,
                                              std::vector<GeneratedToolCall>& out,
                                              ToolCallParseDiagnostics& diagnostics);

} // namespace ninfer::models::qwen3_5::frontend
