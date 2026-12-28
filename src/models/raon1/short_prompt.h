#pragma once

// Raon-1 Mini's short-prompt hybrid path (WP9).
//
// A forward() call of 9..512 tokens (a chat turn's new tokens, a tool result, a thinking-control
// feed) used to take the "wide" MoE path: the matrix kernels, no CPU operands, so every expert of a
// layer the device cache lacks crossed PCIe (1.19 ms each, layer after layer: 22 tokens 1.3-1.5 s,
// 108 tokens 2.6 s, 300 tokens 3.4 s of time to first token, against 0.18 s for 7 tokens). The
// decode hybrid already does better with the same experts: the cached ones on the GPU, the CPU
// pool computing a share of the misses from host memory (0.23 ms an expert for one to three pairs,
// 0.5 ms for eight, +0.06 ms a pair beyond) beside the copies of the rest.
//
// The hybrid keeps the attention, norms, router and shared experts of such a call exactly as they
// are and moves only its routed experts to the vector kernels of a decode call (moe_vector_product
// in groups of eight columns, CPU operands through ExpertDelivery::begin), so the CPU's products
// and the GPU's agree bit for bit and the split of a layer's misses changes no bit of its output.
// What changes against the matrix path is the rounding of the routed experts' float sums.
//
// Ported from iamwavecut/ninfer-all@330e23f6f (perf(models): GGUF MoE decode calls of 9 to 64
// tokens on the vector kernels ..., Apache-2.0; in this tree as the wide CpuExperts calls and
// moe_vector_matrix_ratio) and adapted for prompt calls of Raon-1: the CPU token limit is a
// constructor argument, and a call wider than the hybrid's width is cut into equal pieces.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ninfer::models::raon1 {

struct ShortPromptOptions {
    // NINFER_RAON_SHORT_HYBRID: 0 turns the path off (every call of 9 or more tokens takes the
    // matrix path as before this change).
    bool enabled = true;
    // NINFER_RAON_SHORT_WIDTH: the most tokens one hybrid call takes. The CPU pool's cost is about
    // flat to eight pairs an expert, then 0.06 ms a pair; the GPU's vector kernels pass over an
    // expert's rows once for every eight of its pairs.
    int width = 512;
    // NINFER_RAON_SHORT_MAX: the most tokens a forward() call may have to take the hybrid path;
    // more than `width` of them run as equal pieces of at most `width`. Longer calls (and prompt
    // spans) take the matrix path and the span path.
    int max_tokens = 512;
};

inline int short_prompt_env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') { return fallback; }
    char* end   = nullptr;
    const long x = std::strtol(v, &end, 10);
    return end != v && x >= 0 && x <= 1 << 20 ? int(x) : fallback;
}

// A switch: false/off/no and 0 turn it off, true/on/yes and any other whole number >= 1 turn it on, anything
// else keeps `fallback` (WP9 review: "false"/"off" used to leave the hybrid on).
inline bool short_prompt_env_flag(const char* name, bool fallback) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') { return fallback; }
    std::string s(v);
    for (char& c : s) { c = char(std::tolower(static_cast<unsigned char>(c))); }
    if (s == "false" || s == "off" || s == "no") { return false; }
    if (s == "true" || s == "on" || s == "yes") { return true; }
    return short_prompt_env_int(name, fallback ? 1 : 0) != 0;
}

// The options as the environment sets them (read when an executor is built).
inline ShortPromptOptions short_prompt_options_from_env() {
    ShortPromptOptions o;
    o.enabled    = short_prompt_env_flag("NINFER_RAON_SHORT_HYBRID", true);
    o.width      = std::max(9, short_prompt_env_int("NINFER_RAON_SHORT_WIDTH", o.width));
    o.max_tokens = std::max(o.width, short_prompt_env_int("NINFER_RAON_SHORT_MAX", o.max_tokens));
    return o;
}

// One call of a cut prompt: tokens [first, first + count) with the logits of its last `logit_rows`
// rows, which land at row `logit_dst` of the logits buffer.
struct ShortPromptPiece {
    int first      = 0;
    int count      = 0;
    int logit_rows = 0;
    int logit_dst  = 0;
};

// Cuts a call of `tokens` tokens that wants the logits of its last `logit_rows` into equal pieces of
// at most `width`: the earlier pieces are one longer where the division leaves a remainder. The
// logits of row r of the call (r >= tokens - logit_rows) belong to the piece that holds token r and
// are stored at row r - (tokens - logit_rows) of the buffer, as one call would store them.
inline std::vector<ShortPromptPiece> plan_short_prompt(int tokens, int logit_rows, int width) {
    std::vector<ShortPromptPiece> pieces;
    if (tokens <= 0) { return pieces; }
    width              = std::max(width, 1);
    logit_rows         = std::clamp(logit_rows, 0, tokens);
    const int count    = (tokens + width - 1) / width;
    const int base     = tokens / count;
    const int extra    = tokens % count;
    const int logits_from = tokens - logit_rows;
    int first = 0;
    for (int i = 0; i < count; ++i) {
        ShortPromptPiece p;
        p.first = first;
        p.count = base + (i < extra ? 1 : 0);
        const int begin = std::max(first, logits_from);
        p.logit_rows    = std::max(0, first + p.count - begin);
        p.logit_dst     = p.logit_rows != 0 ? begin - logits_from : 0;
        pieces.push_back(p);
        first += p.count;
    }
    return pieces;
}

} // namespace ninfer::models::raon1
