#include "core/expert_tier.h"
#include "core/replay_capture.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer {

void ExpertTier::replay_event(const char* op, std::size_t layer, std::int32_t expert, float pairs,
                              const void* counts, std::size_t count_size,
                              std::uint8_t count_bytes) const noexcept {
    auto* writer = replay_capture::Writer::current_.load(std::memory_order_relaxed);
    if (!writer) { return; }
    try {
        const Entry* entry = nullptr;
        std::size_t i = 0;
        if (expert >= 0 && layer < experts_.size() && static_cast<std::uint32_t>(expert) < experts_[layer]) {
            i = index(layer, expert);
            entry = &entries_[i];
        }
        std::vector<float> post_counts, inflation(inflation_.begin(), inflation_.end());
        if (counts && layer < experts_.size()) {
            post_counts.reserve(experts_[layer]);
            for (std::size_t e = 0; e < experts_[layer]; ++e) {
                post_counts.push_back(entries_[offset_[layer] + e].count);
            }
        }
        writer->event(replay_capture::kTierEvent, writer->context_call(),
                      static_cast<std::uint32_t>(layer), writer->context_aux(),
                      {replay_capture::Field::S("op", op),
                       replay_capture::Field::I("expert", expert),
                       replay_capture::Field::F("pairs", pairs),
                       replay_capture::Field::F("count", entry ? entry->count : 0.0F),
                       replay_capture::Field::F("age", entry ? entry->age : 0.0F),
                       replay_capture::Field::U("stamp", entry ? entry->stamp : 0),
                       replay_capture::Field::U("last_decode_pass", entry ? entry->last_decode_pass : 0),
                       replay_capture::Field::U("state", entry ? static_cast<std::uint8_t>(entry->state) : 0),
                       replay_capture::Field::Bool("file", entry && entry->file),
                       replay_capture::Field::Bool("cpu", entry && entry->cpu),
                       replay_capture::Field::U("clock", clock_),
                       replay_capture::Field::U("decode_pass", decode_pass_),
                       replay_capture::Field::U("passes", passes_),
                       replay_capture::Field::Bool("prompt_active", prompt_active_),
                       replay_capture::Field::U("prompt_generation", prompt_gen_),
                       replay_capture::Field::U("decode_routes", stats_.decode_routes),
                       replay_capture::Field::U("decode_passes", stats_.decode_passes),
                       replay_capture::Field::U("rounds_run", stats_.rounds_run),
                       replay_capture::Field::U("admit_queries", stats_.admit_queries),
                       replay_capture::Field::U("admit_hits", stats_.admit_hits),
                       replay_capture::Field::U("admit_rejected", stats_.admit_rejected),
                       replay_capture::Field::B("inflation", inflation.data(),
                                                inflation.size() * sizeof(inflation.front())),
                       replay_capture::Field::B("input_counts", counts,
                                                counts ? count_size * count_bytes : 0),
                       replay_capture::Field::B("post_counts", post_counts.data(),
                                                post_counts.size() * sizeof(post_counts.front()))});
    } catch (...) {
        // Observational allocation failure must not change serving behavior.
    }
}

ExpertTier::ExpertTier(std::vector<std::uint32_t> experts, std::vector<std::uint32_t> pools,
                       ExpertTierOptions options)
    : options_(options), experts_(std::move(experts)), pools_(std::move(pools)) {
    if (experts_.empty() || pools_.size() != experts_.size() ||
        !std::isfinite(options_.decay) || options_.decay < 0 || options_.decay > 1 ||
        !std::isfinite(options_.min_gain) || options_.min_gain < 0 ||
        !std::isfinite(options_.min_count) || options_.min_count < 0 ||
        !std::isfinite(options_.gain_ratio) || options_.gain_ratio < 1 ||
        !std::isfinite(options_.seed_scale) || options_.seed_scale < 0 ||
        !std::isfinite(options_.prompt_scale) || options_.prompt_scale < 0 ||
        !std::isfinite(options_.recent_protect_bonus) || options_.recent_protect_bonus < 0) {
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
    prompt_layer_seen_.assign(experts_.size(), 0);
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

float ExpertTier::victim_bonus(std::size_t i) const noexcept {
    if (options_.recent_protect_passes == 0 || options_.recent_protect_bonus <= 0.0F) {
        return 0.0F;
    }
    const std::uint32_t last = entries_[i].last_decode_pass;
    if (last == 0) { return 0.0F; }
    // last is 1-indexed decode_pass_ + 1 when routed; age == 0 during the routing pass itself.
    const std::uint32_t cur = decode_pass_ + 1U;
    if (cur < last) { return 0.0F; }
    return (cur - last) <= options_.recent_protect_passes ? options_.recent_protect_bonus : 0.0F;
}

float ExpertTier::victim_key(std::size_t i) const {
    return key(i) + victim_bonus(i);
}

float ExpertTier::priority(std::size_t layer, std::int32_t expert) const {
    return key(index(layer, expert));
}

float ExpertTier::victim_priority(std::size_t layer, std::int32_t expert) const {
    return victim_key(index(layer, expert));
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
    entry.stamp = ++clock_;
    entry.last_decode_pass = decode_pass_ + 1U;
    ++stats_.decode_routes;
    replay_event("route", layer, expert, pairs);
}

void ExpertTier::close_journal() noexcept {
    spec_open_    = false;
    spec_columns_ = spec_ppc_ = spec_pass_ = spec_filled_ = 0;
    spec_rows_.clear();
}

void ExpertTier::spec_discard() noexcept {
    if (!spec_open_) { return; }
    close_journal();
    ++stats_.spec_rounds_discarded;
    replay_event("spec_discard", 0, -1, 0.0F);
}

// A boundary that makes the journal's pass, ages or session no longer its own: the round can no
// longer be applied as the routes of the pass it was journaled in.
void ExpertTier::invalidate_journal() noexcept {
    if (!spec_open_) { return; }
    close_journal();
    ++stats_.spec_rounds_stale;
}

bool ExpertTier::spec_begin(std::span<const SpecRow> rows, std::uint32_t pairs_per_column) {
    spec_discard();
    if (rows.empty() || rows.size() > kSpecMaxRows || pairs_per_column == 0 ||
        pairs_per_column > kSpecMaxPairsPerColumn) {
        ++stats_.spec_rounds_unfit;
        return false;
    }
    std::uint32_t columns = 0;
    for (const auto& row : rows) {
        if (row.first_column != columns || row.columns == 0) {
            ++stats_.spec_rounds_unfit;
            return false;
        }
        columns += row.columns;
    }
    if (columns > kSpecMaxColumns) {
        ++stats_.spec_rounds_unfit;
        return false;
    }
    const std::size_t total = std::size_t(experts_.size()) * columns * pairs_per_column;
    if (total > kSpecMaxJournalPairs) {
        ++stats_.spec_rounds_unfit;
        return false;
    }
    spec_rows_.assign(rows.begin(), rows.end());
    spec_columns_ = columns;
    spec_ppc_     = pairs_per_column;
    if (spec_ids_.size() < total) { spec_ids_.resize(total); }
    const std::size_t marks = std::size_t(experts_.size()) * columns;
    if (spec_seen_.size() < marks) { spec_seen_.resize(marks); }
    std::fill_n(spec_seen_.begin(), marks, std::uint8_t(0));
    spec_filled_ = 0;
    spec_pass_   = 0;
    spec_open_   = true;
    ++stats_.spec_rounds_journaled;
    return true;
}

void ExpertTier::spec_route(std::size_t layer, std::uint32_t column,
                            std::span<const std::int32_t> ids) {
    if (!spec_open_) { return; }
    if (layer >= experts_.size() || column >= spec_columns_ || ids.size() != spec_ppc_) {
        // A malformed record makes the whole round untrustworthy: drop it rather than learn from
        // the part that arrived.
        close_journal();
        ++stats_.spec_rounds_incomplete;
        return;
    }
    const std::size_t at = (layer * spec_columns_ + column) * spec_ppc_;
    std::uint8_t& seen = spec_seen_[layer * spec_columns_ + column];
    if (seen) {
        // Graph capture/retry may repeat an identical record. A conflicting duplicate is not an
        // idempotent replay: drop the round rather than letting the last writer choose history.
        for (std::uint32_t p = 0; p < spec_ppc_; ++p) {
            if (spec_ids_[at + p] != ids[p]) {
                close_journal();
                ++stats_.spec_rounds_incomplete;
                return;
            }
        }
        return;
    }
    for (std::uint32_t p = 0; p < spec_ppc_; ++p) { spec_ids_[at + p] = ids[p]; }
    seen = 1;
    if (++spec_filled_ == 1) {
        // The pass and the replacement ages the round's routes belong to: spec_commit applies
        // them only while both are still the tier's own.
        spec_pass_ = decode_pass_ + 1U;
        spec_inflation_.assign(inflation_.begin(), inflation_.end());
    }
}

void ExpertTier::spec_route_layer(std::size_t layer, std::span<const std::int32_t> ids) {
    if (!spec_open_) { return; }
    if (ids.size() != std::size_t(spec_columns_) * spec_ppc_) {
        close_journal();
        ++stats_.spec_rounds_incomplete;
        return;
    }
    for (std::uint32_t c = 0; c < spec_columns_; ++c) {
        spec_route(layer, c, ids.subspan(std::size_t(c) * spec_ppc_, spec_ppc_));
        if (!spec_open_) { return; }
    }
}

void ExpertTier::spec_unjournaled() noexcept { ++stats_.spec_calls_unjournaled; }

std::span<const ExpertTier::SpecApplied>
ExpertTier::spec_commit(std::span<const std::uint32_t> committed) {
    spec_applied_.clear();
    if (!spec_open_) { return {}; }
    const std::size_t layers = experts_.size();
    // The journal is only equivalent to learning the committed rows when nothing else touched the
    // tier in between: a pass boundary decays the counts and the replacement ages, and a stale
    // round would then be applied with the wrong age and no decay.
    const bool stale      = spec_pass_ != decode_pass_ + 1U || spec_inflation_ != inflation_;
    const bool incomplete = spec_filled_ != layers * spec_columns_;
    const bool shape      = committed.size() == spec_rows_.size();
    if (stale || incomplete || !shape) {
        ++(stale ? stats_.spec_rounds_stale : stats_.spec_rounds_incomplete);
        close_journal();
        return {};
    }
    std::uint64_t applied_pairs = 0, rejected_pairs = 0;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        const std::uint32_t E = experts_[layer];
        if (spec_counts_.size() < E) { spec_counts_.resize(E); }
        std::fill_n(spec_counts_.begin(), E, 0U);
        const std::size_t base = layer * std::size_t(spec_columns_) * spec_ppc_;
        for (std::size_t r = 0; r < spec_rows_.size(); ++r) {
            const SpecRow& row   = spec_rows_[r];
            const std::uint32_t keep = std::min(committed[r], row.columns);
            for (std::uint32_t c = 0; c < row.columns; ++c) {
                const std::size_t at = base + std::size_t(row.first_column + c) * spec_ppc_;
                for (std::uint32_t p = 0; p < spec_ppc_; ++p) {
                    const std::int32_t e = spec_ids_[at + p];
                    if (e < 0 || std::uint32_t(e) >= E) { continue; }
                    if (c < keep) {
                        ++spec_counts_[std::size_t(e)];
                        ++applied_pairs;
                    } else {
                        ++rejected_pairs;
                    }
                }
            }
        }
        // Exactly the calls a request that had known the acceptance would have made: one per
        // expert of the layer, ascending, with the committed pairs of the whole round.
        for (std::uint32_t e = 0; e < E; ++e) {
            const std::uint32_t count = spec_counts_[e];
            if (!count) { continue; }
            route(layer, std::int32_t(e), float(count));
            spec_applied_.push_back({std::uint32_t(layer), std::int32_t(e), count});
        }
    }
    stats_.spec_committed_pairs += applied_pairs;
    stats_.spec_rejected_pairs  += rejected_pairs;
    close_journal();
    if (auto* writer = replay_capture::Writer::current_.load(std::memory_order_relaxed)) {
        writer->event(replay_capture::kTierEvent, writer->context_call(), 0, writer->context_aux(),
                      {replay_capture::Field::S("op", "spec_commit"),
                       replay_capture::Field::U("committed_pairs", applied_pairs),
                       replay_capture::Field::U("rejected_pairs", rejected_pairs),
                       replay_capture::Field::B("committed", committed.data(),
                                                committed.size() * sizeof(committed.front())),
                       replay_capture::Field::B("applied", spec_applied_.data(),
                                                spec_applied_.size() * sizeof(spec_applied_.front()))});
    }
    return spec_applied_;
}
void ExpertTier::set(std::size_t layer, std::int32_t expert, State state) {
    const auto i = index(layer, expert);
    auto& entry = entries_[i];
    auto& age = inflation_[pools_[layer]];
    if (options_.cost_aware && state == State::Out && entry.state == State::Held)
        age = std::max(age, key(i));
    entry.age = age;
    if (state == State::Held && entry.state != State::Held) {
        entry.stamp = ++clock_;
    }
    entry.state = state;
    replay_event("set", layer, expert, 0.0F);
}

ExpertTier::State ExpertTier::state(std::size_t layer, std::int32_t expert) const {
    return entries_[index(layer, expert)].state;
}

float ExpertTier::count(std::size_t layer, std::int32_t expert) const {
    return entries_[index(layer, expert)].count;
}

void ExpertTier::set_free(std::uint32_t pool, std::uint32_t slots) { free_.at(pool) = slots; }

void ExpertTier::reset() {
    invalidate_journal();
    std::fill(inflation_.begin(), inflation_.end(), 0.F);
    for (auto& e : entries_) {
        e.count = e.age = 0;
        e.stamp = 0;
        e.last_decode_pass = 0;
        e.cpu = false;
        e.state = State::Out;
    }
    clock_ = 0;
    decode_pass_ = 0;
    prompt_active_ = false;
    prompt_gen_ = 0;
    std::fill(prompt_counts_.begin(), prompt_counts_.end(), 0.F);
    std::fill(prompt_layer_seen_.begin(), prompt_layer_seen_.end(), 0);
    std::fill(free_.begin(), free_.end(), 0);
    for (auto& list : cold_) { list.clear(); }
    std::fill(cold_next_.begin(), cold_next_.end(), 0);
    std::fill(cold_ordered_.begin(), cold_ordered_.end(), 0);
    passes_ = 0;
    stats_ = {};
    replay_event("reset", 0, -1, 0.0F);
}

float ExpertTier::steady(float per_pass) const noexcept {
    if (options_.every == 0 || options_.decay >= 1 || !(per_pass > 0)) { return 0; }
    return per_pass * float(options_.every) / (1.0F - options_.decay);
}

void ExpertTier::seed(std::size_t layer, std::span<const std::uint64_t> counts, float per_pass) {
    if (layer >= experts_.size() || counts.size() != experts_[layer]) {
        throw std::invalid_argument("expert tier: the seed describes another layer");
    }
    invalidate_journal();
    double total = 0;
    for (const std::uint64_t c : counts) { total += double(c); }
    const float sum = steady(per_pass) * options_.seed_scale;
    const double scale =
        sum > 0 && total > 0 ? double(sum) / total : (options_.seed_scale == 0.0F ? 0.0 : 1.0);
    const float pool_age = inflation_[pools_[layer]];
    for (std::size_t e = 0; e < counts.size(); ++e) {
        Entry& entry = entries_[offset_[layer] + e];
        entry.count = float(double(counts[e]) * scale);
        entry.age = pool_age;
        entry.stamp = 0;
        entry.last_decode_pass = 0;
    }
    refresh_cold();
    replay_event("seed", layer, -1, per_pass, counts.data(), counts.size(), sizeof(counts[0]));
}

void ExpertTier::begin_prompt() {
    // Under Isolate this changes transient state only. Persistent counts, ages and passes are
    // untouched, so an independent prompt bracket cannot make a speculative journal stale.
    if (!prompt_counts_.empty()) {
        std::fill(prompt_counts_.begin(), prompt_counts_.end(), 0.F);
    }
    std::fill(prompt_layer_seen_.begin(), prompt_layer_seen_.end(), 0);
    prompt_active_ = true;
    ++prompt_gen_;
    ++stats_.prompt_sessions_started;
}

void ExpertTier::retire_prompt(bool cancelled) noexcept {
    // See begin_prompt(): retirement is not a persistent-state boundary under Isolate.
    if (!prompt_active_) { return; }
    if (!prompt_counts_.empty()) {
        std::fill(prompt_counts_.begin(), prompt_counts_.end(), 0.F);
    }
    std::fill(prompt_layer_seen_.begin(), prompt_layer_seen_.end(), 0);
    prompt_active_ = false;
    if (cancelled) { ++stats_.prompt_sessions_cancel; }
    else { ++stats_.prompt_sessions_retired; }
}

void ExpertTier::end_prompt() { retire_prompt(/*cancelled=*/false); }
void ExpertTier::cancel_prompt() { retire_prompt(/*cancelled=*/true); }

float ExpertTier::prompt_count(std::size_t layer, std::int32_t expert) const {
    const std::size_t i = index(layer, expert);
    if (!prompt_active_ || prompt_counts_.empty() || !prompt_layer_seen_[layer]) { return 0.F; }
    return prompt_counts_[i];
}

float ExpertTier::order_count(std::size_t layer, std::int32_t expert) const {
    const std::size_t i = index(layer, expert);
    if (prompt_active_ && !prompt_counts_.empty() && prompt_layer_seen_[layer]) {
        return prompt_counts_[i];
    }
    return entries_[i].count;
}

void ExpertTier::add_transient_prompt(std::size_t layer, std::span<const std::uint32_t> counts,
                                      float per_pass) {
    if (layer >= experts_.size() || counts.size() != experts_[layer]) {
        throw std::invalid_argument("expert tier: the prompt describes another layer");
    }
    // Transient prompt state exists only inside a session the owner opened with begin_prompt():
    // a route that arrives outside one is dropped, so a session that was never opened cannot
    // accumulate, and a session that was retired cannot be revived by a late route.
    if (!prompt_active_) {
        ++stats_.prompt_routes_dropped;
        return;
    }
    if (prompt_counts_.empty()) { prompt_counts_.assign(entries_.size(), 0.F); }
    double total = 0;
    const std::size_t base = offset_[layer];
    for (std::size_t e = 0; e < counts.size(); ++e) {
        prompt_counts_[base + e] += float(counts[e]);
        total += double(prompt_counts_[base + e]);
    }
    if (total > 0) { prompt_layer_seen_[layer] = 1; }
    const float cap_f = steady(per_pass);
    const float bound = cap_f > 0.0F ? cap_f : kMaxTransientSum;
    if (total > double(bound)) {
        const auto scale = float(double(bound) / total);
        for (std::size_t e = 0; e < counts.size(); ++e) { prompt_counts_[base + e] *= scale; }
        ++stats_.transient_scalings;
    }
    ++stats_.prompt_routes_isolated;
}

void ExpertTier::prompt(std::size_t layer, std::span<const std::uint32_t> counts, float per_pass) {
    if (layer >= experts_.size() || counts.size() != experts_[layer]) {
        throw std::invalid_argument("expert tier: the prompt describes another layer");
    }
    if (options_.prompt_policy == ExpertTierOptions::PromptPolicy::Isolate) {
        add_transient_prompt(layer, counts, per_pass);
        return;
    }
    // Legacy cap-bypass fix: prompt_scale <= 0 strictly disables prompt count ingestion
    // instead of letting raw prompt counts accumulate uncapped on top of decode counts.
    if (options_.prompt_scale <= 0.0F) {
        ++stats_.prompt_routes_dropped;
        return;
    }
    double total = 0;
    for (std::size_t e = 0; e < counts.size(); ++e) {
        Entry& entry = entries_[offset_[layer] + e];
        entry.count += float(counts[e]);
        total += double(entry.count);
    }
    const float sum = steady(per_pass) * options_.prompt_scale;
    if (sum > 0 && total > double(sum)) {
        const auto scale = float(double(sum) / total);
        for (std::size_t e = 0; e < counts.size(); ++e) { entries_[offset_[layer] + e].count *= scale; }
    }
    ++stats_.prompt_routes_legacy;
    refresh_cold();
    replay_event("prompt", layer, -1, per_pass, counts.data(), counts.size());
}

void ExpertTier::prompt_narrow(std::size_t layer, std::span<const std::uint32_t> counts,
                               float per_pass) {
    if (layer >= experts_.size() || counts.size() != experts_[layer]) {
        throw std::invalid_argument("expert tier: the prompt describes another layer");
    }
    if (options_.prompt_policy == ExpertTierOptions::PromptPolicy::Isolate) {
        add_transient_prompt(layer, counts, per_pass);
        return;
    }
    for (std::size_t e = 0; e < counts.size(); ++e) {
        if (counts[e] != 0) { route(layer, std::int32_t(e), float(counts[e])); }
    }
    replay_event("prompt_narrow", layer, -1, per_pass, counts.data(), counts.size());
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
            cold_[pools_[layer_of_[i]]].push_back(
                {victim_key(i), options_.lru_ties ? entries_[i].stamp : 0ULL, i});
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
    ++stats_.admit_queries;
    const float candidate = key(index(layer, expert), pairs);
    const std::uint32_t pool = pools_[layer];
    const auto& list         = cold_[pool];
    std::size_t& first       = cold_next_[pool];
    while (first < list.size()) {
        order_cold(pool, first);
        if (entries_[list[first].entry].state == State::Held) { break; }
        ++first;
    }
    // Counts grow within a pass, so the order is a guide: the first beatable expert wins.
    // Recent-hit bonus protects victims only; candidate admission stays on raw key().
    std::size_t held = 0;
    for (std::size_t at = first; at < list.size() && held < kScan; ++at) {
        order_cold(pool, at);
        const std::size_t i   = list[at].entry;
        const Entry& victim   = entries_[i];
        const std::uint32_t l = layer_of_[i];
        const auto e          = std::int32_t(i - offset_[l]);
        if (victim.state != State::Held) { continue; }
        ++held;
        if (l == layer && std::size_t(e) < busy.size() && busy[std::size_t(e)] != 0) {
            ++stats_.admit_blocked_busy;
            continue;
        }
        const float raw_vk = key(i);
        const float bonus  = victim_bonus(i);
        const float prot_vk = raw_vk + bonus;
        const float prot_thr =
            prot_vk + (options_.gain_ratio - 1) * std::max(0.F, prot_vk - inflation_[pool]) +
            options_.min_gain;
        if (candidate >= prot_thr) {
            ++stats_.admit_hits;
            if (auto* writer = replay_capture::Writer::current_.load(std::memory_order_relaxed)) {
                writer->event(replay_capture::kTierEvent, writer->context_call(),
                              static_cast<std::uint32_t>(layer), writer->context_aux(),
                              {replay_capture::Field::S("op", "admission_victim"),
                               replay_capture::Field::I("expert", expert),
                               replay_capture::Field::F("candidate", candidate),
                               replay_capture::Field::U("pool", pool),
                               replay_capture::Field::U("victim_layer", l),
                               replay_capture::Field::I("victim_expert", e),
                               replay_capture::Field::F("victim_raw_key", raw_vk),
                               replay_capture::Field::F("victim_bonus", bonus),
                               replay_capture::Field::F("threshold", prot_thr)});
            }
            return {l, e};
        }
        if (bonus > 0.0F) {
            const float raw_thr =
                raw_vk + (options_.gain_ratio - 1) * std::max(0.F, raw_vk - inflation_[pool]) +
                options_.min_gain;
            if (candidate >= raw_thr) { ++stats_.admit_protected_recent; }
        }
    }
    ++stats_.admit_rejected;
    if (auto* writer = replay_capture::Writer::current_.load(std::memory_order_relaxed)) {
        writer->event(replay_capture::kTierEvent, writer->context_call(),
                      static_cast<std::uint32_t>(layer), writer->context_aux(),
                      {replay_capture::Field::S("op", "admission_rejected"),
                       replay_capture::Field::I("expert", expert),
                       replay_capture::Field::F("candidate", candidate),
                       replay_capture::Field::U("pool", pool)});
    }
    return {};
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
            victims[pool].emplace_back(victim_key(i), i);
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
            const float gain =
                options_.cost_aware
                    ? (-in[c].first - cold -
                       (options_.gain_ratio - 1) * std::max(0.F, cold - inflation_[pool]))
                    : (-in[c].first - options_.gain_ratio * cold);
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
    // The round's own first layer ends the previous pass here, after the journal was opened, so a
    // pass boundary does not drop it: spec_commit compares the pass and the replacement ages the
    // routes were journaled at and drops the round when they moved.
    ++decode_pass_;
    ++stats_.decode_passes;
    if (options_.every != 0 && ++passes_ >= options_.every) {
        passes_ = 0;
        ++stats_.rounds_run;
        if (options_.swaps > 0) {
            result = round_swaps(options_.swaps);
            stats_.swaps_proposed += result.size();
            for (const auto& sw : result) {
                if (sw.out < 0) { ++stats_.swaps_free_fill; }
                else { ++stats_.swaps_evict_proposed; }
            }
        }
        for (auto& age : inflation_) age *= options_.decay;
        for (auto& entry : entries_) {
            entry.count *= options_.decay;
            entry.age *= options_.decay;
        }
    }
    refresh_cold();
    replay_event("end_pass", 0, -1, 0.0F);
    if (auto* writer = replay_capture::Writer::current_.load(std::memory_order_relaxed)) {
        writer->event(replay_capture::kTierEvent, writer->context_call(), 0, writer->context_aux(),
                      {replay_capture::Field::S("op", "end_pass_swaps"),
                       replay_capture::Field::U("swaps", result.size()),
                       replay_capture::Field::B("swap_data", result.data(),
                                                result.size() * sizeof(result.front()))});
    }
    return result;
}

std::vector<ExpertTier::Swap> ExpertTier::settle() {
    ++stats_.settle_calls;
    invalidate_journal();
    if (options_.prompt_policy == ExpertTierOptions::PromptPolicy::Isolate ||
        options_.swaps == 0) {
        ++stats_.settle_suppressed;
        return {};
    }
    auto result = round_swaps(entries_.size());
    stats_.settle_swaps_proposed += result.size();
    stats_.swaps_proposed += result.size();
    for (const auto& sw : result) {
        if (sw.out < 0) { ++stats_.swaps_free_fill; }
        else { ++stats_.swaps_evict_proposed; }
    }
    refresh_cold();
    replay_event("settle", 0, -1, 0.0F);
    if (auto* writer = replay_capture::Writer::current_.load(std::memory_order_relaxed)) {
        writer->event(replay_capture::kTierEvent, writer->context_call(), 0, writer->context_aux(),
                      {replay_capture::Field::S("op", "settle_swaps"),
                       replay_capture::Field::U("swaps", result.size()),
                       replay_capture::Field::B("swap_data", result.data(),
                                                result.size() * sizeof(result.front()))});
    }
    return result;
}

} // namespace ninfer
