#include "core/expert_tier.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer {

ExpertTier::ExpertTier(std::vector<std::uint32_t> experts, std::vector<std::uint32_t> pools,
                       ExpertTierOptions options)
    : options_(options), experts_(std::move(experts)), pools_(std::move(pools)) {
    if (experts_.empty() || pools_.size() != experts_.size() ||
        !std::isfinite(options_.decay) || options_.decay < 0 || options_.decay > 1 ||
        !std::isfinite(options_.min_gain) || options_.min_gain < 0 ||
        !std::isfinite(options_.min_count) || options_.min_count < 0 ||
        !std::isfinite(options_.gain_ratio) || options_.gain_ratio < 1) {
        throw std::invalid_argument("expert tier: invalid layers, pools or options");
    }
    std::uint32_t pool_count = 0;
    for (std::size_t l = 0; l < experts_.size(); ++l) {
        if (experts_[l] == 0) { throw std::invalid_argument("expert tier: a layer has no experts"); }
        offset_.push_back(entries_.size());
        entries_.resize(entries_.size() + experts_[l]);
        layer_of_.resize(entries_.size(), std::uint32_t(l));
        pool_count = std::max(pool_count, pools_[l] + 1);
    }
    free_.assign(pool_count, 0);
    inflation_.resize(pool_count);
    cold_.resize(pool_count);
    cold_next_.assign(pool_count, 0);
    cold_ordered_.assign(pool_count, 0);
}

std::size_t ExpertTier::index(std::size_t layer, std::int32_t expert) const {
    if (layer >= experts_.size() || expert < 0 || std::uint32_t(expert) >= experts_[layer]) {
        throw std::out_of_range("expert tier: no such expert");
    }
    return offset_[layer] + std::size_t(expert);
}

void ExpertTier::observe(Service kind, double us) {
    if (!options_.cost_aware || !(us > 0) || !std::isfinite(us)) return;
    double& ema = kind == Service::Ram ? ram_us_ : kind == Service::Cpu ? cpu_us_ : file_us_;
    ema = ema ? ema + (us - ema) / 32 : us;
}

void ExpertTier::backing(std::size_t layer, std::int32_t expert, bool file, bool cpu) {
    auto& entry = entries_[index(layer, expert)];
    entry.file = file;
    entry.cpu = cpu;
}

float ExpertTier::ratio(Service kind) const {
    const double us = kind == Service::Cpu ? cpu_us_ : kind == Service::Ram ? ram_us_ : file_us_;
    return ram_us_ && us ? float(std::clamp(us / ram_us_, 1.0, 16.0)) : 1.F;
}

// A pool contains one slot size B. Express C/B in units of a RAM transfer
// per slot. A file-backed CPU miss also pays the read part of file service.
float ExpertTier::key(std::size_t i, float extra) const {
    const auto& e = entries_[i];
    if (!options_.cost_aware) return e.count + extra;
    const float cost = (e.cpu ? ratio(Service::Cpu) : 1.F) + (e.file ? ratio() - 1.F : 0.F);
    const float age = e.state == State::Out ? inflation_[pools_[layer_of_[i]]] : e.age;
    return age + (e.count + extra) * std::min(cost, 16.F);
}

float ExpertTier::priority(std::size_t layer, std::int32_t expert) const {
    return key(index(layer, expert));
}

void ExpertTier::route(std::size_t layer, std::span<const std::int32_t> ids) {
    if (layer >= experts_.size()) { throw std::out_of_range("expert tier: no such layer"); }
    for (const std::int32_t id : ids) {
        if (id >= 0 && std::uint32_t(id) < experts_[layer]) {
            route(layer, id, 1.F);
        }
    }
}

void ExpertTier::route(std::size_t layer, std::int32_t expert, float pairs) {
    auto& entry = entries_[index(layer, expert)];
    entry.count += pairs;
    entry.age = inflation_[pools_[layer]];
}

void ExpertTier::set(std::size_t layer, std::int32_t expert, State state) {
    const auto i = index(layer, expert);
    auto& entry = entries_[i];
    auto& age = inflation_[pools_[layer]];
    if (options_.cost_aware && state == State::Out && entry.state == State::Held)
        age = std::max(age, key(i));
    entry.age = age;
    entry.state = state;
}

ExpertTier::State ExpertTier::state(std::size_t layer, std::int32_t expert) const {
    return entries_[index(layer, expert)].state;
}

float ExpertTier::count(std::size_t layer, std::int32_t expert) const {
    return entries_[index(layer, expert)].count;
}

void ExpertTier::set_free(std::uint32_t pool, std::uint32_t slots) { free_.at(pool) = slots; }

void ExpertTier::reset() {
    std::fill(inflation_.begin(), inflation_.end(), 0.F);
    for (auto& e : entries_) {
        e.count = e.age = 0;
        e.cpu = false;
        e.state = State::Out;
    }
    std::fill(free_.begin(), free_.end(), 0);
    for (auto& list : cold_) { list.clear(); }
    std::fill(cold_next_.begin(), cold_next_.end(), 0);
    std::fill(cold_ordered_.begin(), cold_ordered_.end(), 0);
    passes_ = 0;
}

float ExpertTier::steady(float per_pass) const noexcept {
    if (options_.every == 0 || options_.decay >= 1 || !(per_pass > 0)) { return 0; }
    return per_pass * float(options_.every) / (1.0F - options_.decay);
}

void ExpertTier::seed(std::size_t layer, std::span<const std::uint64_t> counts, float per_pass) {
    if (layer >= experts_.size() || counts.size() != experts_[layer]) {
        throw std::invalid_argument("expert tier: the seed describes another layer");
    }
    double total = 0;
    for (const std::uint64_t c : counts) { total += double(c); }
    const float sum = steady(per_pass);
    const double scale = sum > 0 && total > 0 ? double(sum) / total : 1.0;
    for (std::size_t e = 0; e < counts.size(); ++e) {
        entries_[offset_[layer] + e].count = float(double(counts[e]) * scale);
    }
    refresh_cold();
}

void ExpertTier::prompt(std::size_t layer, std::span<const std::uint32_t> counts, float per_pass) {
    if (layer >= experts_.size() || counts.size() != experts_[layer]) {
        throw std::invalid_argument("expert tier: the prompt describes another layer");
    }
    double total = 0;
    for (std::size_t e = 0; e < counts.size(); ++e) {
        Entry& entry = entries_[offset_[layer] + e];
        entry.count += float(counts[e]);
        total += double(entry.count);
    }
    const float sum = steady(per_pass);
    if (sum > 0 && total > double(sum)) {
        const auto scale = float(double(sum) / total);
        for (std::size_t e = 0; e < counts.size(); ++e) { entries_[offset_[layer] + e].count *= scale; }
    }
    refresh_cold();
}

// Orders the leading `count` pairs of `list` ((key, entry), ascending; entries are unique, so
// this is a stable sort's order by key) and leaves the rest after them in some order.
template <class Pair>
void order_prefix(std::vector<Pair>& list, std::size_t count) {
    count = std::min(count, list.size());
    if (count < list.size()) {
        std::nth_element(list.begin(), list.begin() + std::ptrdiff_t(count), list.end());
    }
    std::sort(list.begin(), list.begin() + std::ptrdiff_t(count));
}

void ExpertTier::refresh_cold() {
    for (auto& list : cold_) { list.clear(); }
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].state == State::Held) {
            cold_[pools_[layer_of_[i]]].emplace_back(key(i), i);
        }
    }
    // Most passes admit a few misses: the coldest few hundred serve every scan of a pass.
    for (std::size_t pool = 0; pool < cold_.size(); ++pool) {
        order_prefix(cold_[pool], kColdOrdered);
        cold_ordered_[pool] = std::min(kColdOrdered, cold_[pool].size());
    }
    std::fill(cold_next_.begin(), cold_next_.end(), 0);
}

void ExpertTier::order_cold(std::uint32_t pool, std::size_t at) {
    auto& list = cold_[pool];
    if (at < cold_ordered_[pool] || at >= list.size()) { return; }
    std::sort(list.begin() + std::ptrdiff_t(cold_ordered_[pool]), list.end());
    cold_ordered_[pool] = list.size();
}

ExpertTier::Victim ExpertTier::admission_victim(std::size_t layer, std::int32_t expert,
                                                float pairs,
                                                std::span<const unsigned char> busy) {
    const float candidate = key(index(layer, expert), pairs);
    const std::uint32_t pool = pools_[layer];
    const auto& list         = cold_[pool];
    std::size_t& first       = cold_next_[pool];
    while (first < list.size()) {
        order_cold(pool, first);
        if (entries_[list[first].second].state == State::Held) { break; }
        ++first;
    }
    // Counts grow within a pass, so the order is a guide: the first beatable expert wins.
    std::size_t held = 0;
    for (std::size_t at = first; at < list.size() && held < kScan; ++at) {
        order_cold(pool, at);
        const std::size_t i   = list[at].second;
        const Entry& victim   = entries_[i];
        const std::uint32_t l = layer_of_[i];
        const auto e          = std::int32_t(i - offset_[l]);
        if (victim.state != State::Held) { continue; }
        ++held;
        if (l == layer && std::size_t(e) < busy.size() && busy[std::size_t(e)] != 0) { continue; }
        // Preserve AW's operation order in the plain tier; the cost-aware 3090 path keeps its
        // aged/keyed comparison. Besides being clearer, this avoids a last-bit gain change that
        // the whole-sort regression compares exactly.
        const bool admits = options_.cost_aware
                                ? candidate >= key(i) + (options_.gain_ratio - 1) *
                                                               std::max(0.F, key(i) - inflation_[pool]) +
                                                           options_.min_gain
                                : candidate >= options_.gain_ratio * victim.count + options_.min_gain;
        if (admits) { return {l, e, victim.count, false, true}; }
    }
    return {};
}

ExpertTier::Victim ExpertTier::background_victim(std::size_t layer, std::int32_t expert,
                                                 std::size_t busy_layer,
                                                 std::span<const unsigned char> busy) {
    const Entry& cand = entries_[index(layer, expert)];
    if (cand.state != State::Out) { return {}; }
    const float candidate    = cand.count; // routes already observed: never double-count pairs
    const std::uint32_t pool = pools_[layer];
    if (cold_[pool].empty()) { refresh_cold(); }
    const auto& list   = cold_[pool];
    std::size_t& first = cold_next_[pool];
    while (first < list.size()) {
        order_cold(pool, first);
        if (entries_[list[first].second].state == State::Held) { break; }
        ++first;
    }
    Victim best;
    std::size_t held = 0;
    for (std::size_t at = first; at < list.size() && held < kScan; ++at) {
        order_cold(pool, at);
        const std::size_t i   = list[at].second;
        const Entry& victim   = entries_[i];
        const std::uint32_t l = layer_of_[i];
        const auto e          = std::int32_t(i - offset_[l]);
        if (victim.state != State::Held) { continue; }
        ++held;
        if (l == busy_layer && std::size_t(e) < busy.size() && busy[std::size_t(e)] != 0) {
            if (!best.saw_busy || victim.count < best.busy_count) {
                best.busy_count = victim.count;
            }
            best.saw_busy = true;
            continue;
        }
        if (!best.has_non_busy || victim.count < best.count) {
            best.has_non_busy = true;
            best.layer        = l;
            best.expert       = e;
            best.count        = victim.count;
        }
    }
    if (!best.has_non_busy) {
        best.expert = -1;
        return best;
    }
    if (candidate < options_.min_count ||
        candidate < options_.gain_ratio * best.count + options_.min_gain) {
        best.expert = -1;
    }
    return best;
}

std::vector<ExpertTier::Swap> ExpertTier::round_swaps(std::size_t cap) const {
    std::vector<Swap> swaps;
    // Candidates hottest first, victims coldest first, each (key, entry) with the lower entry
    // first among equal counts. A pool's swaps come out best gain first and the round keeps at
    // most `cap`, so only its first free + cap candidates and cap victims need an order.
    std::vector<std::vector<std::pair<float, std::size_t>>> candidates(cold_.size()),
        victims(cold_.size());
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        const std::uint32_t pool = pools_[layer_of_[i]];
        if (entries_[i].state == State::Held) {
            victims[pool].emplace_back(key(i), i);
        } else if (entries_[i].state == State::Out && entries_[i].count >= options_.min_count) {
            candidates[pool].emplace_back(-key(i), i);
        }
    }
    const auto split = [&](std::size_t i) {
        const std::uint32_t l = layer_of_[i];
        return std::pair{l, std::int32_t(i - offset_[l])};
    };
    for (std::size_t pool = 0; pool < cold_.size(); ++pool) {
        auto& in  = candidates[pool];
        auto& out = victims[pool];
        const std::size_t used = std::min(in.size(), std::size_t(free_[pool]) + cap);
        order_prefix(in, used);
        order_prefix(out, std::min(out.size(), cap));
        std::size_t next = 0;
        for (std::size_t c = 0; c < used; ++c) {
            const auto [layer, expert] = split(in[c].second);
            if (c < free_[pool]) {
                swaps.push_back({layer, expert, 0, -1, key(in[c].second) - inflation_[pool]});
                continue;
            }
            if (next == std::min(out.size(), cap)) { break; }
            const float cold = out[next].first;
            const float gain = options_.cost_aware
                                   ? -in[c].first - cold -
                                         (options_.gain_ratio - 1) *
                                             std::max(0.F, cold - inflation_[pool])
                                   : entries_[in[c].second].count -
                                         options_.gain_ratio * entries_[out[next].second].count;
            if (gain < options_.min_gain) { break; }
            const auto [victim_layer, victim] = split(out[next++].second);
            swaps.push_back({layer, expert, victim_layer, victim, gain});
        }
    }
    std::stable_sort(swaps.begin(), swaps.end(),
                     [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    if (swaps.size() > cap) { swaps.resize(cap); }
    return swaps;
}

std::vector<ExpertTier::Swap> ExpertTier::end_pass() {
    std::vector<Swap> result;
    if (options_.every != 0 && ++passes_ >= options_.every) {
        passes_ = 0;
        result = round_swaps(options_.swaps);
        for (auto& age : inflation_) age *= options_.decay;
        for (auto& entry : entries_) {
            entry.count *= options_.decay;
            entry.age *= options_.decay;
        }
    }
    refresh_cold();
    return result;
}

std::vector<ExpertTier::Swap> ExpertTier::settle() {
    auto result = round_swaps(entries_.size());
    refresh_cold();
    return result;
}

// ---- The automatic expert-cache policy (ExpertAutoPolicy): presets and "key=value" overrides. ----

ExpertAutoPolicy expert_auto_policy_preset(std::string_view name) {
    ExpertAutoPolicy policy; // "quiet"
    if (name == "quiet") { return policy; }
    if (name == "legacy") {
        // Raon's auto block as it was before the churn throttle (executor.cpp, "ported from AW1 /
        // inkling2"): GreedyDual cost-aware tier, CPU-miss promotion and one background fill a
        // token, rounds dripped between layers when the call had no demand copies.
        policy.tier.cost_aware = true;
        policy.tier.decay      = 0.95F;
        policy.tier.gain_ratio = 1.5F;
        policy.tier.min_gain   = 2.0F;
        policy.promote_misses     = 2;
        policy.bg_fills_per_token = 1;
        policy.bg_fill_max_bytes  = 16ULL << 20;
        policy.pace_rounds        = true;
        policy.eot_only           = false;
        policy.round_queue_max    = 0;
        return policy;
    }
    if (name == "explicit") {
        // What a fixed --expert-cache-mib cache runs: default tier, no promotion, no pacing.
        policy.promote_misses     = 0;
        policy.bg_fills_per_token = 1;
        policy.pace_rounds        = false;
        policy.eot_only           = false;
        policy.round_queue_max    = 0;
        return policy;
    }
    throw std::invalid_argument("expert policy: no preset '" + std::string(name) +
                                "' (quiet, legacy, explicit)");
}

namespace {

bool parse_bool(const std::string& item, const std::string& value) {
    if (value == "1" || value == "on" || value == "true" || value == "yes") { return true; }
    if (value == "0" || value == "off" || value == "false" || value == "no") { return false; }
    throw std::invalid_argument("expert policy: '" + item + "' wants 0/1/on/off");
}

std::uint64_t parse_uint(const std::string& item, const std::string& value, std::uint64_t max) {
    if (value.empty() || value[0] == '-' || value[0] == '+') {
        throw std::invalid_argument("expert policy: '" + item + "' wants a whole number");
    }
    errno           = 0;
    char* end       = nullptr;
    const auto n    = std::strtoull(value.c_str(), &end, 10);
    if (errno != 0 || end == value.c_str() || *end != '\0' || n > max) {
        throw std::invalid_argument("expert policy: '" + item + "' wants a whole number up to " +
                                    std::to_string(max));
    }
    return n;
}

float parse_float(const std::string& item, const std::string& value) {
    errno       = 0;
    char* end   = nullptr;
    const float f = std::strtof(value.c_str(), &end);
    if (value.empty() || errno != 0 || end == value.c_str() || *end != '\0' || !std::isfinite(f)) {
        throw std::invalid_argument("expert policy: '" + item + "' wants a number");
    }
    return f;
}

} // namespace

ExpertAutoPolicy parse_expert_auto_policy(std::string_view spec, ExpertAutoPolicy base) {
    constexpr std::uint64_t kMaxMib = 1ULL << 20;
    std::size_t at = 0;
    while (at < spec.size()) {
        while (at < spec.size() && (spec[at] == ',' || spec[at] == ';' || spec[at] == ' ' ||
                                    spec[at] == '\t' || spec[at] == '\n')) {
            ++at;
        }
        std::size_t end = at;
        while (end < spec.size() && spec[end] != ',' && spec[end] != ';' && spec[end] != ' ' &&
               spec[end] != '\t' && spec[end] != '\n') {
            ++end;
        }
        if (end == at) { break; }
        const std::string item(spec.substr(at, end - at));
        at = end;
        const auto eq = item.find('=');
        if (eq == std::string::npos) {
            base = expert_auto_policy_preset(item);
            continue;
        }
        const std::string key = item.substr(0, eq), value = item.substr(eq + 1);
        auto& t               = base.tier;
        if (key == "preset") {
            base = expert_auto_policy_preset(value);
        } else if (key == "cost_aware") {
            t.cost_aware = parse_bool(item, value);
        } else if (key == "every") {
            t.every = std::uint32_t(parse_uint(item, value, 1u << 20));
        } else if (key == "swaps") {
            t.swaps = std::uint32_t(parse_uint(item, value, 1u << 20));
        } else if (key == "decay") {
            t.decay = parse_float(item, value);
            if (t.decay < 0 || t.decay > 1) {
                throw std::invalid_argument("expert policy: '" + item + "' wants 0..1");
            }
        } else if (key == "min_gain") {
            t.min_gain = parse_float(item, value);
            if (t.min_gain < 0) { throw std::invalid_argument("expert policy: '" + item + "' wants >= 0"); }
        } else if (key == "min_count") {
            t.min_count = parse_float(item, value);
            if (t.min_count < 0) { throw std::invalid_argument("expert policy: '" + item + "' wants >= 0"); }
        } else if (key == "gain_ratio") {
            t.gain_ratio = parse_float(item, value);
            if (t.gain_ratio < 1) { throw std::invalid_argument("expert policy: '" + item + "' wants >= 1"); }
        } else if (key == "promote") {
            base.promote_misses = std::uint32_t(parse_uint(item, value, 254));
        } else if (key == "bg") {
            base.bg_fills_per_token = std::uint32_t(parse_uint(item, value, 1u << 20));
        } else if (key == "bg_mib") {
            base.bg_fill_max_bytes = parse_uint(item, value, kMaxMib) << 20;
        } else if (key == "pace") {
            base.pace_rounds = parse_bool(item, value);
        } else if (key == "eot_only") {
            base.eot_only = parse_bool(item, value);
        } else if (key == "eot_mib") {
            base.eot_round_bytes = parse_uint(item, value, kMaxMib) << 20;
        } else if (key == "eot_frac") {
            base.eot_gap_fraction = parse_float(item, value);
            if (!(base.eot_gap_fraction > 0) || base.eot_gap_fraction > 4) {
                throw std::invalid_argument("expert policy: '" + item + "' wants 0..4");
            }
        } else if (key == "queue_max") {
            base.round_queue_max = std::uint32_t(parse_uint(item, value, 1u << 20));
        } else {
            throw std::invalid_argument("expert policy: unknown key '" + key + "'");
        }
    }
    // The end-of-token gate sits inside the paced rounds: eot_only without pace does nothing, so refuse it
    // rather than print an eot_only=1 policy that is not in force (WP1 review).
    if (base.eot_only && !base.pace_rounds) {
        throw std::invalid_argument(
            "expert policy: eot_only=1 needs pace=1 (the end-of-token gate is part of the paced rounds)");
    }
    return base;
}

ExpertAutoPolicy expert_auto_policy_from_env(const char* environment_variable) {
    const char* value = environment_variable ? std::getenv(environment_variable) : nullptr;
    if (value == nullptr || *value == '\0') { return {}; }
    try {
        return parse_expert_auto_policy(value, {});
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(std::string(environment_variable) + ": " + error.what());
    }
}

std::string describe_expert_auto_policy(const ExpertAutoPolicy& p) {
    char line[384];
    std::snprintf(line, sizeof line,
                  "cost_aware=%d every=%u swaps=%u decay=%g gain_ratio=%g min_gain=%g min_count=%g "
                  "promote=%u bg=%u bg_mib=%llu pace=%d eot_only=%d eot_mib=%llu eot_frac=%g "
                  "queue_max=%u",
                  int(p.tier.cost_aware), p.tier.every, p.tier.swaps, double(p.tier.decay),
                  double(p.tier.gain_ratio), double(p.tier.min_gain), double(p.tier.min_count),
                  p.promote_misses, p.bg_fills_per_token,
                  (unsigned long long)(p.bg_fill_max_bytes >> 20), int(p.pace_rounds),
                  int(p.eot_only), (unsigned long long)(p.eot_round_bytes >> 20),
                  double(p.eot_gap_fraction), p.round_queue_max);
    return line;
}

} // namespace ninfer
