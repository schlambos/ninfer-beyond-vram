// Ported from AW2 `~/ninfer-lab/src/ninfer-agnes` branch exp/agnes31-aw2 @
// 3c1fc4c0fd8993e98d000042fef5b5984301a044, file src/models/qwen4_exp/expert_cache.{h,cpp};
// the byte-size-class partition and per-class slot pools come from AW2 commit
// 908401b9ac59c6bfb341bf06ac6571212fb18981 (feat(qwen4_exp): segregate ExpertCache slots
// into optimal byte-size classes per layer, reusing ExpertTier). Adapted for G7's
// exp/agnes31-g7 branch and its mixed-width Agnes 3.1 Flash STQ artifact. G7 adaptations:
// profile-ranked lending for the 4-chunk span loans, ExpertTier counts seeded from the
// profile alongside the slots, and elastic slot addresses ordered by own.order so each
// layer keeps its live slots in one contiguous byte prefix instead of one per class.
#include "models/qwen4_exp/expert_cache.h"

#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/mapped_host_copy.h"
#include "core/pinned_memory.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace ninfer::models::qwen4_exp {
namespace {

constexpr std::uint64_t kAlign   = 256;
// Zero bytes after every slot's down matrix, which the GGUF expert matrix kernel reads past a down
// row's end (expert_stream.cpp says why they must be zeros, not the next slot's gate).
constexpr std::uint64_t kTail    = 256;
constexpr std::size_t kMaxClasses = 4;

// The slot of an expert that lives in device memory for good, which no slot holds.
constexpr std::int32_t kFixedSlot = std::numeric_limits<std::int32_t>::max();

std::uint64_t aligned(std::uint64_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

std::uint64_t expert_need_of(const ExpertCacheLayer& banks, std::size_t e) {
    return aligned(std::uint64_t(banks.gate.bytes_of(e))) +
           aligned(std::uint64_t(banks.up.bytes_of(e))) +
           aligned(std::uint64_t(banks.down.bytes_of(e)) + kTail);
}

struct SizeClassPlan {
    std::uint64_t slot_bytes = 0;
    std::vector<std::size_t> members;
};

// Optimal 1D contiguous partition of movable experts by required aligned slot bytes into at most
// `kMaxClasses` tight classes when the spread exceeds 10%. Minimizes total byte footprint
// sum_c (|c| * max_need_c); prefers a single class when the waste saving is under 2%.
std::vector<SizeClassPlan> partition_classes(const ExpertCacheLayer& banks,
                                             const std::vector<std::size_t>& movable_ids) {
    if (movable_ids.empty()) {
        const std::uint64_t fallback = aligned(std::uint64_t(banks.gate.slot_bytes())) +
                                       aligned(std::uint64_t(banks.up.slot_bytes())) +
                                       aligned(std::uint64_t(banks.down.slot_bytes()) + kTail);
        return {{fallback, {}}};
    }
    std::map<std::uint64_t, std::vector<std::size_t>> by_size;
    for (const std::size_t e : movable_ids) { by_size[expert_need_of(banks, e)].push_back(e); }
    const std::uint64_t min_sz = by_size.begin()->first;
    const std::uint64_t max_sz = by_size.rbegin()->first;
    if (by_size.size() == 1 || max_sz * 10 <= min_sz * 11) {
        return {{max_sz, movable_ids}};
    }
    std::vector<std::uint64_t> sizes;
    std::vector<std::uint64_t> prefix_cnt{0};
    std::vector<std::vector<std::size_t>> buckets;
    sizes.reserve(by_size.size());
    buckets.reserve(by_size.size());
    for (auto& [sz, ids] : by_size) {
        sizes.push_back(sz);
        prefix_cnt.push_back(prefix_cnt.back() + std::uint64_t(ids.size()));
        buckets.push_back(std::move(ids));
    }
    const std::size_t m = sizes.size();
    const std::size_t k_max = std::min(kMaxClasses, m);
    constexpr std::uint64_t kInf = std::numeric_limits<std::uint64_t>::max() / 4;
    std::vector<std::vector<std::uint64_t>> dp(k_max + 1, std::vector<std::uint64_t>(m + 1, kInf));
    std::vector<std::vector<std::size_t>> prev(k_max + 1, std::vector<std::size_t>(m + 1, 0));
    dp[0][0] = 0;
    for (std::size_t k = 1; k <= k_max; ++k) {
        for (std::size_t j = k; j <= m; ++j) {
            for (std::size_t i = k - 1; i < j; ++i) {
                const std::uint64_t cost =
                    dp[k - 1][i] + (prefix_cnt[j] - prefix_cnt[i]) * sizes[j - 1];
                if (cost < dp[k][j]) {
                    dp[k][j]   = cost;
                    prev[k][j] = i;
                }
            }
        }
    }
    const std::uint64_t one_cost = prefix_cnt[m] * sizes[m - 1];
    std::size_t chosen = 1;
    for (std::size_t k = 2; k <= k_max; ++k) {
        if (dp[k][m] * 50 < dp[chosen][m] * 49) { chosen = k; }
    }
    if (dp[chosen][m] * 50 >= one_cost * 49) {
        return {{max_sz, movable_ids}};
    }
    std::vector<SizeClassPlan> out(chosen);
    std::size_t j = m;
    for (std::size_t k = chosen; k >= 1; --k) {
        const std::size_t i = prev[k][j];
        out[k - 1].slot_bytes = sizes[j - 1];
        for (std::size_t b = i; b < j; ++b) {
            out[k - 1].members.insert(out[k - 1].members.end(),
                                      buckets[b].begin(), buckets[b].end());
        }
        std::sort(out[k - 1].members.begin(), out[k - 1].members.end());
        j = i;
    }
    return out;
}

struct SlotGroup {
    std::size_t layer        = 0;
    std::size_t cls          = 0;
    std::uint64_t slot_bytes = 0;
    std::size_t movable      = 0;
    std::uint32_t have       = 0;
    std::vector<std::uint64_t> counts; // profile counts for movable experts in this class
};

// Allocates slots from `bytes` across (layer, class) groups. For single-class uniform layers
// this matches the original even / count-ranked sharing; for mixed-width layers it ranks by
// hits per byte (count / slot_bytes) and balances unranked coverage fraction across layers.
std::vector<std::uint32_t> share_group_slots(std::uint64_t bytes,
                                             const std::vector<SlotGroup>& groups,
                                             std::size_t mtp_layer) {
    const std::size_t n = groups.size();
    std::vector<std::uint32_t> out(n, 0);
    if (n == 0 || bytes == 0) { return out; }
    const auto room = [&](std::size_t g) {
        return groups[g].movable > groups[g].have + out[g]
                   ? groups[g].movable - groups[g].have - out[g]
                   : std::size_t(0);
    };
    const bool ranked = std::any_of(groups.begin(), groups.end(),
                                    [](const SlotGroup& g) { return !g.counts.empty(); });
    bool single_class = true;
    std::map<std::size_t, std::size_t> layer_cls_count;
    std::map<std::size_t, std::uint64_t> layer_movable;
    std::map<std::size_t, std::uint64_t> layer_weighted_bytes;
    for (const auto& g : groups) {
        if (++layer_cls_count[g.layer] > 1) { single_class = false; }
        layer_movable[g.layer] += g.movable;
        layer_weighted_bytes[g.layer] += std::uint64_t(g.movable) * g.slot_bytes;
    }
    const auto give_layer_even = [&](std::size_t target_layer, std::uint64_t& budget) {
        std::uint64_t per_slot_sum = 0;
        for (const auto& [l, m] : layer_movable) {
            if (m > 0) { per_slot_sum += layer_weighted_bytes[l] / m; }
        }
        if (per_slot_sum == 0) { return; }
        const std::uint64_t even = budget / per_slot_sum;
        if (single_class) {
            for (std::size_t g = 0; g < n; ++g) {
                if (target_layer != ~std::size_t{0} && groups[g].layer != target_layer) { continue; }
                const auto take = std::uint32_t(std::min<std::uint64_t>(even, room(g)));
                const auto fit =
                    std::uint32_t(std::min<std::uint64_t>(take, budget / groups[g].slot_bytes));
                out[g] += fit;
                budget -= std::uint64_t(fit) * groups[g].slot_bytes;
            }
            return;
        }
        std::uint64_t total_layer_bytes = 0;
        for (const auto& [l, wb] : layer_weighted_bytes) {
            if (target_layer == ~std::size_t{0} || l == target_layer) { total_layer_bytes += wb; }
        }
        const double frac = total_layer_bytes > 0
                                ? std::min(1.0, double(budget) / double(total_layer_bytes))
                                : 0.0;
        for (std::size_t g = 0; g < n; ++g) {
            if (target_layer != ~std::size_t{0} && groups[g].layer != target_layer) { continue; }
            const auto want = std::uint64_t(double(groups[g].movable) * frac);
            const auto take = std::min<std::uint64_t>(want, room(g));
            const auto fit  = std::min<std::uint64_t>(take, budget / groups[g].slot_bytes);
            out[g] += std::uint32_t(fit);
            budget -= fit * groups[g].slot_bytes;
        }
        if (target_layer == ~std::size_t{0}) {
            for (bool placed = true; placed;) {
                placed = false;
                for (std::size_t g = 0; g < n; ++g) {
                    if (room(g) == 0 || groups[g].slot_bytes > budget) { continue; }
                    ++out[g];
                    budget -= groups[g].slot_bytes;
                    placed = true;
                }
            }
        }
    };
    if (!ranked) {
        give_layer_even(~std::size_t{0}, bytes);
        return out;
    }
    if (mtp_layer != ~std::size_t{0}) {
        give_layer_even(mtp_layer, bytes);
    }
    // (hits_per_byte, count, group index), highest density first. For uniform slot_bytes this
    // matches pure count order identically.
    std::vector<std::tuple<double, std::uint64_t, std::size_t>> pairs;
    for (std::size_t g = 0; g < n; ++g) {
        if (groups[g].layer == mtp_layer || groups[g].counts.empty()) { continue; }
        std::vector<std::uint64_t> counts = groups[g].counts;
        std::sort(counts.begin(), counts.end(), std::greater<>());
        const double inv = groups[g].slot_bytes > 0 ? 1.0 / double(groups[g].slot_bytes) : 0.0;
        for (std::size_t j = groups[g].have; j < counts.size() && counts[j] > 0; ++j) {
            pairs.emplace_back(double(counts[j]) * inv, counts[j], g);
        }
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        if (std::get<0>(a) != std::get<0>(b)) { return std::get<0>(a) > std::get<0>(b); }
        return std::get<1>(a) > std::get<1>(b);
    });
    for (const auto& [density, count, g] : pairs) {
        if (room(g) == 0 || groups[g].slot_bytes > bytes) { continue; }
        ++out[g];
        bytes -= groups[g].slot_bytes;
    }
    for (bool placed = true; placed;) {
        placed = false;
        for (std::size_t g = 0; g < n; ++g) {
            if (groups[g].layer == mtp_layer || room(g) == 0 || groups[g].slot_bytes > bytes) {
                continue;
            }
            ++out[g];
            bytes -= groups[g].slot_bytes;
            placed = true;
        }
    }
    return out;
}

} // namespace

struct ExpertCache::Layer {
    struct Class {
        std::uint32_t pool_id    = 0;
        std::uint64_t slot_bytes = 0;
        std::size_t movable      = 0;
        std::uint32_t base_slots = 0, extra_slots = 0, extra_live = 0;
        std::uint64_t extra_at   = 0;
        std::byte* extra_base    = nullptr;
        std::vector<std::int32_t> free_slots;
        std::vector<std::int32_t> base_slot_ids;
        std::vector<std::int32_t> extra_slot_ids;
        std::array<std::vector<std::int32_t>, 6> lent_slot_ids;
        std::vector<std::size_t> members;
    };

    ExpertCacheLayer banks;
    std::vector<Class> classes;
    std::vector<std::uint32_t> class_of; // per expert
    std::uint32_t slots      = 0;
    std::uint32_t extra_slots = 0, extra_live = 0;
    DeviceBuffer storage;
    DeviceBuffer extra;
    std::byte* extra_base              = nullptr;
    std::uint64_t extra_region_bytes   = 0;
    std::array<std::pair<std::uintptr_t, std::uintptr_t>, 6> lent_span{};
    std::vector<std::byte*> slot_addr;
    std::vector<std::uint32_t> slot_class;
    std::vector<std::int32_t> slot_of;   // a held or pending expert's slot, kFixedSlot, or -1
    std::size_t fixed = 0;               // experts in device memory for good
    std::vector<std::int32_t> expert_of; // a slot's held or pending expert, else -1
    std::vector<unsigned char> pending;  // its copy is in flight: the tables still read the host
    std::vector<std::uint64_t> total;
    // Admitted by the misses since the last observe: its routes then were misses.
    std::vector<unsigned char> fresh;
    bool handed_over   = false;
    bool dirty         = false;
    bool variable_down = false;
    std::vector<const void*> current[3];
    std::size_t staging = 0; // byte offset of its three tables in the pinned staging

    [[nodiscard]] const ExpertBank& bank(int k) const {
        return k == 0 ? banks.gate : k == 1 ? banks.up : banks.down;
    }

    [[nodiscard]] const std::vector<const void*>& device_bank(int k) const {
        const auto& projection = bank(k);
        return projection.device.empty() ? projection.host : projection.device;
    }

    [[nodiscard]] std::int32_t add_slot(std::uint32_t c, std::byte* addr) {
        const auto slot = std::int32_t(slots++);
        slot_addr.push_back(addr);
        slot_class.push_back(c);
        expert_of.push_back(-1);
        return slot;
    }

    [[nodiscard]] std::byte* slot_base(std::int64_t slot) const {
        return slot_addr[std::size_t(slot)];
    }

    [[nodiscard]] bool has_lent() const {
        for (const auto& span : lent_span) {
            if (span.second > span.first) { return true; }
        }
        return false;
    }

    [[nodiscard]] std::uint32_t total_free() const {
        std::uint32_t sum = 0;
        for (const auto& cls : classes) { sum += std::uint32_t(cls.free_slots.size()); }
        return sum;
    }

    // The addresses of the fixed experts' gate entries.
    [[nodiscard]] std::pair<std::uintptr_t, std::uintptr_t> fixed_gates() const {
        std::pair<std::uintptr_t, std::uintptr_t> out{};
        for (std::size_t e = 0; e < experts() && fixed != 0; ++e) {
            if (!banks.gate.fixed(e)) { continue; }
            const auto at = reinterpret_cast<std::uintptr_t>(banks.gate.device[e]);
            out           = out.second == 0 ? std::pair{at, at + 1}
                                            : std::pair{std::min(out.first, at), std::max(out.second, at + 1)};
        }
        return out;
    }

    // The backed slots, which an elastic cache's `slots` numbers exceed.
    [[nodiscard]] std::uint32_t live() const { return slots - extra_slots + extra_live; }

    [[nodiscard]] std::uint64_t offset(int k, std::size_t e) const {
        const std::uint64_t g = aligned(std::uint64_t(banks.gate.bytes_of(e)));
        const std::uint64_t u = aligned(std::uint64_t(banks.up.bytes_of(e)));
        return k == 0 ? 0 : k == 1 ? g : g + u;
    }

    [[nodiscard]] std::size_t experts() const { return slot_of.size(); }
    // The experts that slots can hold.
    [[nodiscard]] std::size_t movable() const { return experts() - fixed; }

    void point_slot(std::int32_t expert, std::int32_t slot) {
        const auto e = std::size_t(expert);
        for (int k = 0; k < 3; ++k) {
            current[k][e] = bank(k).p51.entry(slot_base(slot) + offset(k, e), e);
        }
        dirty = true;
    }

    // Names an expert in the device tables: a mapped host expert's device alias, not its CPU address.
    void point_device(std::int32_t expert) {
        for (int k = 0; k < 3; ++k) {
            current[k][std::size_t(expert)] = device_bank(k)[std::size_t(expert)];
        }
        dirty = true;
    }
};

ExpertCache::ExpertCache(DeviceContext& device, std::vector<ExpertCacheLayer> layers,
                         std::span<const std::uint64_t> bytes_by_rank,
                         const std::vector<std::vector<std::uint64_t>>* profile, bool last_is_mtp,
                         ExpertTierOptions tier, ExpertFiles* files)
    : device_(device), files_(files) {
    if (profile != nullptr && profile->size() != layers.size()) {
        throw std::invalid_argument("expert cache: the profile describes other layers");
    }
    bool located              = false;
    std::size_t staging_bytes = 0;
    std::vector<std::vector<std::uint32_t>> pools_per_expert;
    std::uint32_t next_pool = 0;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto& banks               = layers[index];
        const std::size_t experts = banks.gate.host.size();
        if (experts == 0 || banks.up.host.size() != experts || banks.down.host.size() != experts) {
            throw std::invalid_argument("expert cache: a layer's banks differ in expert count");
        }
        for (const auto* bank : {&banks.gate, &banks.up, &banks.down}) {
            if (!bank->device.empty() && bank->device.size() != experts) {
                throw std::invalid_argument("expert cache: host and device alias counts differ");
            }
            if (!bank->p51.mask.empty() &&
                (bank->p51.mask.size() != experts || bank->device.size() != experts)) {
                throw std::invalid_argument(
                    "expert cache: a bank of two formats needs its entries");
            }
            if (!bank->located.empty() && (files_ == nullptr || bank->located.size() != experts)) {
                throw std::invalid_argument("expert cache: located experts need their files");
            }
            for (std::size_t e = 0; e < experts; ++e) {
                if (bank->fixed(e) != banks.gate.fixed(e)) {
                    throw std::invalid_argument("expert cache: a part of an expert is fixed");
                }
                if (bank->located.empty() && bank->host[e] == nullptr && !bank->fixed(e)) {
                    throw std::invalid_argument("expert cache: an expert has no bytes");
                }
            }
            located = located || !bank->located.empty();
        }
        if (profile != nullptr && (*profile)[index].size() != experts) {
            throw std::invalid_argument("expert cache: the profile's bank width differs");
        }
        Layer layer;
        std::vector<std::size_t> movable_ids;
        std::int64_t min_down = std::numeric_limits<std::int64_t>::max();
        std::int64_t max_down = 0;
        layer.slot_of.assign(experts, -1);
        for (std::size_t e = 0; e < experts; ++e) {
            if (banks.gate.fixed(e)) {
                layer.slot_of[e] = kFixedSlot;
                ++layer.fixed;
                continue;
            }
            movable_ids.push_back(e);
            const auto d = banks.down.bytes_of(e);
            min_down     = std::min(min_down, d);
            max_down     = std::max(max_down, d);
        }
        layer.variable_down = !movable_ids.empty() && min_down != max_down;
        const auto plan     = partition_classes(banks, movable_ids);
        layer.class_of.assign(experts, 0);
        layer.classes.resize(plan.size());
        std::vector<std::uint32_t> expert_pools(experts, 0);
        for (std::size_t c = 0; c < plan.size(); ++c) {
            auto& cls      = layer.classes[c];
            cls.pool_id    = next_pool++;
            cls.slot_bytes = plan[c].slot_bytes;
            cls.movable    = plan[c].members.size();
            cls.members    = plan[c].members;
            for (const std::size_t e : cls.members) {
                layer.class_of[e] = std::uint32_t(c);
                expert_pools[e]   = cls.pool_id;
            }
        }
        for (std::size_t e = 0; e < experts; ++e) {
            if (layer.slot_of[e] == kFixedSlot) { expert_pools[e] = layer.classes[0].pool_id; }
        }
        layer.banks = std::move(banks);
        layer.pending.assign(experts, 0);
        layer.total.assign(experts, 0);
        layer.fresh.assign(experts, 0);
        for (int k = 0; k < 3; ++k) { layer.current[k] = layer.device_bank(k); }
        layer.staging = staging_bytes;
        staging_bytes += 3 * experts * sizeof(void*);
        pools_per_expert.push_back(std::move(expert_pools));
        layers_.push_back(std::move(layer));
    }
    if (profile != nullptr) {
        profile_ = *profile;
        for (std::size_t index = 0; index < layers_.size(); ++index) {
            for (std::size_t e = 0; e < layers_[index].experts(); ++e) {
                if (layers_[index].slot_of[e] == kFixedSlot) { profile_[index][e] = 0; }
            }
        }
    }
    if (last_is_mtp && !layers_.empty()) { mtp_ = layers_.size() - 1; }
    std::map<std::size_t, std::vector<std::size_t>> on_rank;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        on_rank[layers_[index].banks.rank].push_back(index);
    }
    for (const auto& [rank, members] : on_rank) {
        std::vector<SlotGroup> groups;
        for (const auto index : members) {
            const Layer& layer = layers_[index];
            for (std::size_t c = 0; c < layer.classes.size(); ++c) {
                const auto& cls = layer.classes[c];
                SlotGroup g{index, c, cls.slot_bytes, cls.movable, 0, {}};
                if (!profile_.empty()) {
                    g.counts.reserve(cls.members.size());
                    for (const std::size_t e : cls.members) {
                        g.counts.push_back(profile_[index][e]);
                    }
                }
                groups.push_back(std::move(g));
            }
        }
        const std::uint64_t bytes = rank < bytes_by_rank.size() ? bytes_by_rank[rank] : 0;
        const auto counts         = share_group_slots(bytes, groups, mtp_);
        std::vector<std::uint64_t> layer_bytes(layers_.size(), 0);
        for (std::size_t gi = 0; gi < groups.size(); ++gi) {
            layer_bytes[groups[gi].layer] += std::uint64_t(counts[gi]) * groups[gi].slot_bytes;
        }
        for (const auto index : members) {
            if (layer_bytes[index] == 0) { continue; }
            Layer& layer = layers_[index];
            RankBinding bind(device_, rank);
            layer.storage = DeviceBuffer(layer_bytes[index]);
            layer.storage.fill(0);
        }
        std::vector<std::uint64_t> layer_cursor(layers_.size(), 0);
        for (std::size_t gi = 0; gi < groups.size(); ++gi) {
            const auto count = counts[gi];
            if (count == 0) { continue; }
            Layer& layer = layers_[groups[gi].layer];
            auto& cls    = layer.classes[groups[gi].cls];
            auto* base   = static_cast<std::byte*>(layer.storage.p) + layer_cursor[groups[gi].layer];
            layer_cursor[groups[gi].layer] += std::uint64_t(count) * cls.slot_bytes;
            cls.base_slots = count;
            cls.base_slot_ids.reserve(count);
            for (std::uint32_t s = 0; s < count; ++s) {
                const auto id = layer.add_slot(std::uint32_t(groups[gi].cls),
                                               base + std::size_t(s) * cls.slot_bytes);
                cls.base_slot_ids.push_back(id);
            }
            for (auto it = cls.base_slot_ids.rbegin(); it != cls.base_slot_ids.rend(); ++it) {
                cls.free_slots.push_back(*it);
            }
            stats_.slots += count;
        }
    }
    staging_ = std::make_unique<PinnedHostBuffer>(std::max<std::size_t>(staging_bytes, 64));
    void* mapped = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&mapped, staging_->data(), 0));
    staging_mapped_ = static_cast<const std::byte*>(mapped);
    tier_           = std::make_unique<ExpertTier>(pools_per_expert, tier);
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        const auto& banks = layers_[index].banks;
        for (std::size_t e = 0; e < layers_[index].experts(); ++e) {
            if (layers_[index].slot_of[e] == kFixedSlot) {
                tier_->set(index, std::int32_t(e), ExpertTier::State::Fixed);
                continue;
            }
            float cost = 1.0F;
            for (const auto* bank : {&banks.gate, &banks.up, &banks.down}) {
                if (bank->host[e] == nullptr) {
                    cost = std::max(cost, bank->located[e].miss_cost());
                }
            }
            tier_->weigh(index, std::int32_t(e), cost);
        }
        for (const auto& cls : layers_[index].classes) {
            tier_->set_free(cls.pool_id, std::uint32_t(cls.free_slots.size()));
        }
    }
    side_.assign(device_.size(), nullptr);
    evicted_.assign(device_.size(), nullptr);
    uploaded_.assign(device_.size(), nullptr);
    handover_.assign(device_.size(), nullptr);
    holding_.assign(device_.size(), 0);
    spare_.assign(device_.size(), {});
    for (const auto& [rank, members] : on_rank) {
        RankBinding bind(device_, rank);
        CUDA_CHECK(cudaStreamCreateWithFlags(&side_[rank], cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&evicted_[rank], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&uploaded_[rank], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&handover_[rank], cudaEventDisableTiming));
        load_mapped_copy();
    }
    if (located) { loader_ = std::make_unique<HostWorkerPool>(1, 4 * layers_.size()); }
}

ExpertCache::~ExpertCache() {
    loader_.reset();
    for (std::size_t r = 0; r < side_.size(); ++r) {
        if (side_[r] == nullptr) { continue; }
        RankBinding bind(device_, r);
        ninfer::wait_for_stream(side_[r]);
        cudaStreamDestroy(side_[r]);
        cudaEventDestroy(evicted_[r]);
        cudaEventDestroy(uploaded_[r]);
        cudaEventDestroy(handover_[r]);
    }
    for (const auto& copy : copies_) {
        auto& spare = spare_[layers_[copy.layer].banks.rank];
        if (copy.done != nullptr && std::find(spare.begin(), spare.end(), copy.done) == spare.end()) {
            spare.push_back(copy.done);
        }
    }
    for (std::size_t r = 0; r < spare_.size(); ++r) {
        if (spare_[r].empty()) { continue; }
        RankBinding bind(device_, r);
        for (auto event : spare_[r]) { cudaEventDestroy(event); }
    }
}

cudaEvent_t ExpertCache::take_event(std::size_t rank) {
    auto& spare = spare_[rank];
    if (!spare.empty()) {
        const cudaEvent_t event = spare.back();
        spare.pop_back();
        return event;
    }
    RankBinding bind(device_, rank);
    cudaEvent_t event = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
}

bool ExpertCache::copy_in(const Layer& layer, std::int32_t expert, std::int32_t slot,
                          cudaStream_t stream, std::vector<ExpertFiles::Item>& items) {
    const auto e      = static_cast<std::size_t>(expert);
    const bool pinned = layer.banks.gate.host[e] != nullptr && layer.banks.up.host[e] != nullptr &&
                        layer.banks.down.host[e] != nullptr;
    for (int k = 0; k < 3; ++k) {
        const ExpertBank& bank = layer.bank(k);
        const auto bytes       = std::size_t(bank.bytes_of(e));
        std::byte* target      = layer.slot_base(slot) + layer.offset(k, e);
        if (pinned) {
            if (bytes > 0) {
                CUDA_CHECK(cudaMemcpyAsync(target, bank.host[e], bytes, cudaMemcpyHostToDevice,
                                           stream));
            }
            if (k == 2 && layer.variable_down) {
                CUDA_CHECK(cudaMemsetAsync(target + bytes, 0, kTail, stream));
            }
        } else {
            items.push_back({&bank.located[e], target});
        }
    }
    return pinned;
}

std::shared_ptr<ExpertCache::Load> ExpertCache::load(std::size_t rank,
                                                     std::vector<ExpertFiles::Item> items,
                                                     cudaEvent_t done) {
    auto out = std::make_shared<Load>();
    loading_ = loader_->submit([this, rank, done, out, items = std::move(items)] {
        try {
            RankBinding bind(device_, rank);
            files_->follow(rank, side_[rank]);
            files_->copy(rank, items, side_[rank]);
            CUDA_CHECK(cudaEventRecord(done, side_[rank]));
            out->state.store(Load::State::Queued, std::memory_order_release);
        } catch (...) {
            out->state.store(Load::State::Failed, std::memory_order_release);
        }
    });
    return out;
}

void ExpertCache::wait_side(std::size_t rank) {
    if (loading_.valid()) { loading_.get(); }
    CUDA_CHECK(ninfer::wait_for_stream(side_[rank]));
}

void ExpertCache::drop(Layer& layer, std::size_t index, std::int32_t expert) {
    const std::int32_t slot = layer.slot_of[std::size_t(expert)];
    if (slot < 0) { return; }
    const auto c = layer.class_of[std::size_t(expert)];
    auto& cls    = layer.classes[c];
    layer.slot_of[std::size_t(expert)] = -1;
    layer.expert_of[std::size_t(slot)] = -1;
    layer.pending[std::size_t(expert)] = 0;
    layer.point_device(expert);
    cls.free_slots.push_back(slot);
    tier_->set(index, expert, ExpertTier::State::Out);
    tier_->set_free(cls.pool_id, std::uint32_t(cls.free_slots.size()));
}

void ExpertCache::revoke(std::size_t index, std::span<const std::int32_t> experts) {
    std::lock_guard lock(mutex_);
    Layer& layer = layers_.at(index);
    RankBinding bind(device_, layer.banks.rank);
    for (const std::int32_t expert : experts) { drop(layer, index, expert); }
    upload(layer, layer.banks.stream);
}

void ExpertCache::observe(std::size_t index, std::span<const std::int32_t> ids, bool learn) {
    std::lock_guard lock(mutex_);
    Layer& layer = layers_.at(index);
    for (const std::int32_t id : ids) {
        if (id < 0 || std::size_t(id) >= layer.experts()) { continue; }
        ++layer.total[std::size_t(id)];
        ++stats_.routes;
        if (layer.slot_of[std::size_t(id)] >= 0 && !layer.pending[std::size_t(id)] &&
            !layer.fresh[std::size_t(id)]) {
            ++stats_.hits;
        }
    }
    if (learn) {
        tier_->route(index, ids);
    } else if (prompting_ && !prompt_continuation_ && index != mtp_) {
        if (pending_prompt_counts_.size() != layers_.size()) {
            pending_prompt_counts_.resize(layers_.size());
        }
        auto& acc = pending_prompt_counts_[index];
        if (acc.size() != layer.experts()) { acc.assign(layer.experts(), 0U); }
        for (const std::int32_t id : ids) {
            if (id >= 0 && std::size_t(id) < acc.size()) { ++acc[std::size_t(id)]; }
        }
        pending_prompt_active_ = true;
    }
    std::fill(layer.fresh.begin(), layer.fresh.end(), 0);
}

void ExpertCache::upload(Layer& layer, cudaStream_t stream) {
    auto* staging           = static_cast<std::byte*>(staging_->data());
    const std::size_t bytes = layer.experts() * sizeof(void*);
    const bool compute      = stream == layer.banks.stream;
    for (int k = 0; k < 3; ++k) {
        const std::size_t at = layer.staging + std::size_t(k) * bytes;
        std::memcpy(staging + at, layer.current[k].data(), bytes);
        if (compute) {
            copy_from_mapped(layer.bank(k).table, staging_mapped_ + at, bytes, stream);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(layer.bank(k).table, staging + at, bytes,
                                       cudaMemcpyHostToDevice, stream));
        }
    }
    layer.dirty = false;
}

void ExpertCache::land() {
    std::vector<std::pair<cudaEvent_t, std::size_t>> landed;
    for (auto it = copies_.begin(); it != copies_.end();) {
        const auto loaded = it->load ? it->load->state.load(std::memory_order_acquire)
                                     : Load::State::Queued;
        if (loaded == Load::State::Reading) {
            ++it;
            continue;
        }
        if (loaded == Load::State::Failed) {
            drop(layers_[it->layer], it->layer, it->expert);
            const std::pair<cudaEvent_t, std::size_t> event{it->done,
                                                            layers_[it->layer].banks.rank};
            if (std::find(landed.begin(), landed.end(), event) == landed.end()) {
                landed.push_back(event);
            }
            it = copies_.erase(it);
            continue;
        }
        const cudaError_t status = cudaEventQuery(it->done);
        if (status == cudaErrorNotReady) {
            ++it;
            continue;
        }
        CUDA_CHECK(status);
        Layer& layer                           = layers_[it->layer];
        layer.pending[std::size_t(it->expert)] = 0;
        layer.point_slot(it->expert, it->slot);
        tier_->set(it->layer, it->expert, ExpertTier::State::Held);
        const std::pair<cudaEvent_t, std::size_t> event{it->done, layer.banks.rank};
        if (std::find(landed.begin(), landed.end(), event) == landed.end()) {
            landed.push_back(event);
        }
        it = copies_.erase(it);
    }
    for (const auto& [event, rank] : landed) {
        const bool used = std::any_of(copies_.begin(), copies_.end(),
                                      [&](const Copy& copy) { return copy.done == event; });
        if (!used) { spare_[rank].push_back(event); }
    }
}

void ExpertCache::adapt() {
    std::lock_guard lock(mutex_);
    land();
    auto round = tier_->end_pass();
    if (!round.empty()) {
        queued_                 = std::move(round);
        const std::size_t every = std::max<std::uint32_t>(tier_->options().every, 1);
        const std::size_t least = (std::size_t(tier_->options().swaps) + 3) / 4;
        share_                  = (std::max(queued_.size(), least) + every - 1) / every;
    }
    const std::size_t take = std::min(share_, queued_.size());
    const std::vector<ExpertTier::Swap> swaps(queued_.begin(),
                                              queued_.begin() + std::ptrdiff_t(take));
    queued_.erase(queued_.begin(), queued_.begin() + std::ptrdiff_t(take));
    std::vector<Copy> started;
    for (const auto& swap : swaps) {
        Layer& layer = layers_[swap.layer];
        if (layer.slot_of[std::size_t(swap.in)] >= 0) { continue; }
        const auto c      = layer.class_of[std::size_t(swap.in)];
        auto& cls         = layer.classes[c];
        std::int32_t slot = -1;
        if (swap.out >= 0) {
            if (layer.class_of[std::size_t(swap.out)] != c) { continue; }
            slot = layer.slot_of[std::size_t(swap.out)];
            if (slot < 0 || layer.pending[std::size_t(swap.out)]) { continue; }
            layer.slot_of[std::size_t(swap.out)] = -1;
            layer.point_device(swap.out);
            tier_->set(swap.layer, swap.out, ExpertTier::State::Out);
        } else {
            if (cls.free_slots.empty()) { continue; }
            slot = cls.free_slots.back();
            cls.free_slots.pop_back();
        }
        layer.expert_of[std::size_t(slot)]  = swap.in;
        layer.slot_of[std::size_t(swap.in)] = slot;
        layer.pending[std::size_t(swap.in)] = 1;
        tier_->set(swap.layer, swap.in, ExpertTier::State::Pending);
        started.push_back({swap.layer, swap.in, slot, nullptr, nullptr});
    }
    std::map<std::size_t, cudaStream_t> side_tables;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (!layer.dirty) { continue; }
        const std::size_t rank = layer.banks.rank;
        RankBinding bind(device_, rank);
        if (index == mtp_) {
            upload(layer, layer.banks.stream);
        } else {
            upload(layer, side_[rank]);
            side_tables[rank] = layer.banks.stream;
        }
    }
    for (const auto& [rank, compute] : side_tables) {
        RankBinding bind(device_, rank);
        CUDA_CHECK(cudaEventRecord(uploaded_[rank], side_[rank]));
        CUDA_CHECK(cudaStreamWaitEvent(compute, uploaded_[rank], 0));
    }
    struct Located {
        std::vector<ExpertFiles::Item> items;
        std::vector<Copy> copies;
    };
    std::map<std::size_t, cudaEvent_t> round_done;
    std::map<std::size_t, Located> located;
    std::map<std::size_t, bool> after_draft;
    for (const bool mtp : {false, true}) {
        for (auto copy : started) {
            if ((copy.layer == mtp_) != mtp) { continue; }
            Layer& layer           = layers_[copy.layer];
            const std::size_t rank = layer.banks.rank;
            RankBinding bind(device_, rank);
            if (mtp && !after_draft[rank]) {
                CUDA_CHECK(cudaEventRecord(evicted_[rank], layer.banks.stream));
                CUDA_CHECK(cudaStreamWaitEvent(side_[rank], evicted_[rank], 0));
                after_draft[rank] = true;
            }
            for (int k = 0; k < 3; ++k) {
                stats_.copied_bytes +=
                    std::uint64_t(layer.bank(k).bytes_of(std::size_t(copy.expert)));
            }
            ++stats_.admitted;
            auto& group = located[rank];
            if (!copy_in(layer, copy.expert, copy.slot, side_[rank], group.items)) {
                group.copies.push_back(copy);
                continue;
            }
            cudaEvent_t& done = round_done[rank];
            if (done == nullptr) { done = take_event(rank); }
            copy.done = done;
            copies_.push_back(copy);
        }
    }
    for (const auto& [rank, done] : round_done) {
        RankBinding bind(device_, rank);
        CUDA_CHECK(cudaEventRecord(done, side_[rank]));
    }
    for (auto& [rank, group] : located) {
        if (group.copies.empty()) { continue; }
        const cudaEvent_t done = take_event(rank);
        const auto loading     = load(rank, std::move(group.items), done);
        for (Copy& copy : group.copies) {
            copy.done = done;
            copy.load = loading;
            copies_.push_back(copy);
        }
    }
    for (const auto& layer : layers_) {
        for (const auto& cls : layer.classes) {
            tier_->set_free(cls.pool_id, std::uint32_t(cls.free_slots.size()));
        }
    }
}

void ExpertCache::seed(const std::vector<std::vector<std::uint64_t>>& counts) {
    std::lock_guard lock(mutex_);
    if (counts.size() != layers_.size()) {
        throw std::invalid_argument("expert cache: the profile describes other layers");
    }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer              = layers_[index];
        const std::size_t experts = layer.experts();
        if (counts[index].size() != experts) {
            throw std::invalid_argument("expert cache: the profile's bank width differs");
        }
        std::vector<std::int32_t> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
            return counts[index][std::size_t(a)] > counts[index][std::size_t(b)];
        });
        RankBinding bind(device_, layer.banks.rank);
        std::vector<ExpertFiles::Item> items;
        for (const std::int32_t expert : order) {
            if (counts[index][std::size_t(expert)] == 0) { break; }
            if (layer.slot_of[std::size_t(expert)] >= 0) { continue; }
            auto& cls = layer.classes[layer.class_of[std::size_t(expert)]];
            if (cls.free_slots.empty()) { continue; }
            const std::int32_t slot = cls.free_slots.back();
            cls.free_slots.pop_back();
            (void)copy_in(layer, expert, slot, layer.banks.stream, items);
            for (int k = 0; k < 3; ++k) {
                stats_.copied_bytes += std::uint64_t(layer.bank(k).bytes_of(std::size_t(expert)));
            }
            layer.slot_of[std::size_t(expert)] = slot;
            layer.expert_of[std::size_t(slot)] = expert;
            layer.point_slot(expert, slot);
            tier_->set(index, expert, ExpertTier::State::Held);
            ++stats_.admitted;
        }
        if (!items.empty()) { files_->copy(layer.banks.rank, items, layer.banks.stream); }
        if (layer.dirty) { upload(layer, layer.banks.stream); }
        CUDA_CHECK(ninfer::wait_for_stream(layer.banks.stream));
        for (const auto& cls : layer.classes) {
            tier_->set_free(cls.pool_id, std::uint32_t(cls.free_slots.size()));
        }
        // Seed the tier counts from the same profile: the profile-filled slots keep their hot
        // experts instead of being evicted as zero-count entries by the first misses.
        tier_->seed(index, counts[index], 8.0F);
    }
}

std::vector<std::vector<std::uint64_t>> ExpertCache::totals() const {
    std::lock_guard lock(mutex_);
    std::vector<std::vector<std::uint64_t>> out;
    out.reserve(layers_.size());
    for (const Layer& layer : layers_) { out.push_back(layer.total); }
    return out;
}

const void* ExpertCache::cached(std::size_t index, int k, std::int32_t expert) const {
    std::lock_guard lock(mutex_);
    const Layer& layer = layers_.at(index);
    const auto e       = static_cast<std::size_t>(expert);
    return layer.slot_of.at(e) >= 0 && !layer.pending[e] ? layer.current[k][e] : nullptr;
}

ExpertCacheStats ExpertCache::stats() const noexcept {
    std::lock_guard lock(mutex_);
    return stats_;
}

void ExpertCache::hand_over(std::size_t index) {
    std::lock_guard lock(mutex_);
    layers_.at(index).handed_over = true;
}

void ExpertCache::counts(std::size_t index, std::span<const std::int32_t> experts,
                         std::span<float> out) const {
    std::lock_guard lock(mutex_);
    for (const std::int32_t e : experts) { out[std::size_t(e)] = tier_->weight(index, e); }
}

bool ExpertCache::admit(std::size_t index, std::int32_t expert,
                        std::span<const unsigned char> in_use, Admitted& out) {
    std::lock_guard lock(mutex_);
    Layer& layer = layers_.at(index);
    if (!layer.handed_over || layer.live() == 0 || expert < 0 ||
        std::size_t(expert) >= layer.experts() || layer.slot_of[std::size_t(expert)] >= 0 ||
        in_use.size() < layer.experts()) {
        return false;
    }
    const auto c      = layer.class_of[std::size_t(expert)];
    auto& cls         = layer.classes[c];
    std::int32_t slot = -1;
    out               = Admitted{};
    if (!cls.free_slots.empty()) {
        slot = cls.free_slots.back();
        cls.free_slots.pop_back();
        tier_->set_free(cls.pool_id, std::uint32_t(cls.free_slots.size()));
    } else {
        const auto victim = tier_->admission_victim(index, expert, in_use);
        if (victim.expert < 0) { return false; }
        slot = layer.slot_of[std::size_t(victim.expert)];
        if (slot < 0 || layer.pending[std::size_t(victim.expert)] ||
            layer.slot_class[std::size_t(slot)] != c) {
            return false;
        }
        out.victim                                = victim.expert;
        layer.slot_of[std::size_t(victim.expert)] = -1;
        for (int k = 0; k < 3; ++k) {
            out.victim_entry[k] = layer.device_bank(k)[std::size_t(victim.expert)];
        }
        const bool owed = layer.dirty;
        layer.point_device(victim.expert);
        layer.dirty = owed; // the caller patches the entry
        tier_->set(index, victim.expert, ExpertTier::State::Out);
    }
    tier_->admitted(cls.pool_id, 1);
    place(layer, index, expert, slot, out);
    return true;
}

bool ExpertCache::admit_free(std::size_t index, std::int32_t expert, Admitted& out) {
    std::lock_guard lock(mutex_);
    Layer& layer = layers_.at(index);
    if (!layer.handed_over || expert < 0 || std::size_t(expert) >= layer.experts() ||
        layer.slot_of[std::size_t(expert)] >= 0) {
        return false;
    }
    auto& cls = layer.classes[layer.class_of[std::size_t(expert)]];
    if (cls.free_slots.empty()) { return false; }
    out                     = Admitted{};
    const std::int32_t slot = cls.free_slots.back();
    cls.free_slots.pop_back();
    tier_->set_free(cls.pool_id, std::uint32_t(cls.free_slots.size()));
    place(layer, index, expert, slot, out);
    return true;
}

void ExpertCache::place(Layer& layer, std::size_t index, std::int32_t expert, std::int32_t slot,
                        Admitted& out) {
    const auto e = std::size_t(expert);
    for (int k = 0; k < 3; ++k) { out.slot[k] = layer.slot_base(slot) + layer.offset(k, e); }
    const bool owed = layer.dirty;
    layer.point_slot(expert, slot);
    layer.dirty                        = owed;
    layer.slot_of[std::size_t(expert)] = slot;
    layer.expert_of[std::size_t(slot)] = expert;
    layer.fresh[std::size_t(expert)]   = 1;
    tier_->set(index, expert, ExpertTier::State::Held);
    ++stats_.admitted;
}

std::array<void*, 3> ExpertCache::tables(std::size_t index) const {
    const Layer& layer = layers_.at(index);
    return {layer.banks.gate.table, layer.banks.up.table, layer.banks.down.table};
}

ExpertCache::Ranges ExpertCache::storage(std::size_t index) const {
    std::lock_guard lock(mutex_);
    const Layer& layer = layers_.at(index);
    const auto range   = [](const DeviceBuffer& buffer) {
        const auto begin = reinterpret_cast<std::uintptr_t>(buffer.p);
        return std::pair<std::uintptr_t, std::uintptr_t>{begin, begin + buffer.bytes};
    };
    const auto elastic = reinterpret_cast<std::uintptr_t>(layer.extra_base);
    return {range(layer.storage),
            {elastic, elastic + layer.extra_region_bytes},
            layer.lent_span[0],
            layer.lent_span[1],
            layer.lent_span[2],
            layer.lent_span[3],
            layer.lent_span[4],
            layer.lent_span[5],
            layer.fixed_gates()};
}

std::vector<std::uint64_t> ExpertCache::grow(std::span<const std::uint64_t> bytes_by_rank) {
    std::lock_guard lock(mutex_);
    if (!loans_.empty() || elastic()) {
        throw std::logic_error("expert cache: grow before lending buffers, or an elastic cache");
    }
    std::vector<std::uint64_t> added(bytes_by_rank.size(), 0);
    std::map<std::size_t, std::vector<std::size_t>> on_rank;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        const Layer& layer = layers_[index];
        if (layer.extra.p == nullptr && layer.slots < layer.movable()) {
            on_rank[layer.banks.rank].push_back(index);
        }
    }
    for (const auto& [rank, members] : on_rank) {
        if (rank >= bytes_by_rank.size()) { continue; }
        std::vector<SlotGroup> groups;
        for (const auto index : members) {
            const Layer& layer = layers_[index];
            for (std::size_t c = 0; c < layer.classes.size(); ++c) {
                const auto& cls = layer.classes[c];
                SlotGroup g{index, c, cls.slot_bytes, cls.movable, cls.base_slots, {}};
                if (!profile_.empty()) {
                    g.counts.reserve(cls.members.size());
                    for (const std::size_t e : cls.members) {
                        g.counts.push_back(profile_[index][e]);
                    }
                }
                groups.push_back(std::move(g));
            }
        }
        const auto more = share_group_slots(bytes_by_rank[rank], groups, mtp_);
        std::vector<std::uint64_t> layer_bytes(layers_.size(), 0);
        for (std::size_t gi = 0; gi < groups.size(); ++gi) {
            layer_bytes[groups[gi].layer] += std::uint64_t(more[gi]) * groups[gi].slot_bytes;
        }
        for (const auto index : members) {
            if (layer_bytes[index] == 0) { continue; }
            Layer& layer = layers_[index];
            RankBinding bind(device_, rank);
            layer.extra = DeviceBuffer(layer_bytes[index]);
            layer.extra.fill(0);
            layer.extra_base         = static_cast<std::byte*>(layer.extra.p);
            layer.extra_region_bytes = layer.extra.bytes;
        }
        std::vector<std::uint64_t> layer_cursor(layers_.size(), 0);
        for (std::size_t gi = 0; gi < groups.size(); ++gi) {
            const auto count = more[gi];
            if (count == 0) { continue; }
            const auto index = groups[gi].layer;
            Layer& layer     = layers_[index];
            auto& cls        = layer.classes[groups[gi].cls];
            auto* base       = layer.extra_base + layer_cursor[index];
            layer_cursor[index] += std::uint64_t(count) * cls.slot_bytes;
            cls.extra_base  = base;
            cls.extra_slots = cls.extra_live = count;
            layer.extra_slots += count;
            layer.extra_live += count;
            for (std::uint32_t s = 0; s < count; ++s) {
                const auto id = layer.add_slot(std::uint32_t(groups[gi].cls),
                                               base + std::size_t(s) * cls.slot_bytes);
                cls.extra_slot_ids.push_back(id);
                cls.free_slots.insert(cls.free_slots.begin(), id);
            }
            stats_.slots += count;
            added[rank] += std::uint64_t(count) * cls.slot_bytes;
            tier_->set_free(cls.pool_id, std::uint32_t(cls.free_slots.size()));
        }
    }
    return added;
}

std::vector<std::uint64_t> ExpertCache::lend(std::span<const Loan> loans) {
    std::lock_guard lock(mutex_);
    if (!loans_.empty()) { throw std::logic_error("expert cache: buffers are lent once"); }
    std::vector<std::uint64_t> added(device_.size(), 0);
    std::map<std::size_t, std::vector<std::size_t>> on_rank;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        on_rank[layers_[index].banks.rank].push_back(index);
    }
    std::map<std::size_t, std::size_t> lent_by_rank;
    for (const Loan& loan : loans) {
        if (loan.rank >= device_.size() || loan.base == nullptr || loan.bytes == 0) {
            throw std::invalid_argument("expert cache: a lent buffer needs a rank and bytes");
        }
        const std::size_t k = lent_by_rank[loan.rank]++;
        if (k >= std::tuple_size_v<decltype(Layer::lent_span)>) {
            throw std::invalid_argument("expert cache: at most four lent buffers a rank");
        }
        const auto it = on_rank.find(loan.rank);
        if (it == on_rank.end()) { continue; }
        std::vector<SlotGroup> groups;
        for (const auto index : it->second) {
            const Layer& layer = layers_[index];
            if (layer.live() >= layer.movable()) { continue; }
            for (std::size_t c = 0; c < layer.classes.size(); ++c) {
                const auto& cls  = layer.classes[c];
                const auto have  = cls.base_slots + cls.extra_live +
                                  std::uint32_t(cls.lent_slot_ids[0].size() +
                                                cls.lent_slot_ids[1].size() +
                                                cls.lent_slot_ids[2].size() +
                                                cls.lent_slot_ids[3].size() +
                                                cls.lent_slot_ids[4].size() +
                                                cls.lent_slot_ids[5].size());
                SlotGroup group{index, c, cls.slot_bytes, cls.movable, have, {}};
                if (!profile_.empty()) {
                    group.counts.reserve(cls.members.size());
                    for (const std::size_t e : cls.members) {
                        group.counts.push_back(profile_[index][e]);
                    }
                }
                groups.push_back(std::move(group));
            }
        }
        // G7's four-chunk prompt span keeps these lent slots in the cache through decode: rank
        // them with the routing profile like the cache's own slots instead of even coverage.
        const auto more = share_group_slots(loan.bytes, groups, ~std::size_t{0});
        RankBinding bind(device_, loan.rank);
        CUDA_CHECK(ninfer::fill_and_wait(loan.base, 0, loan.bytes));
        std::vector<std::uint64_t> layer_bytes(layers_.size(), 0);
        for (std::size_t gi = 0; gi < groups.size(); ++gi) {
            layer_bytes[groups[gi].layer] += std::uint64_t(more[gi]) * groups[gi].slot_bytes;
        }
        auto* at = static_cast<std::byte*>(loan.base);
        std::vector<std::byte*> layer_base(layers_.size(), nullptr);
        std::vector<std::uint64_t> layer_cursor(layers_.size(), 0);
        for (const auto index : it->second) {
            if (layer_bytes[index] == 0) { continue; }
            layer_base[index]            = at;
            const auto begin             = reinterpret_cast<std::uintptr_t>(at);
            layers_[index].lent_span[k]  = {begin, begin + layer_bytes[index]};
            at += layer_bytes[index];
        }
        for (std::size_t gi = 0; gi < groups.size(); ++gi) {
            const auto count = more[gi];
            if (count == 0) { continue; }
            const auto index = groups[gi].layer;
            Layer& layer     = layers_[index];
            auto& cls        = layer.classes[groups[gi].cls];
            auto* base       = layer_base[index] + layer_cursor[index];
            layer_cursor[index] += std::uint64_t(count) * cls.slot_bytes;
            for (std::uint32_t s = 0; s < count; ++s) {
                const auto id = layer.add_slot(std::uint32_t(groups[gi].cls),
                                               base + std::size_t(s) * cls.slot_bytes);
                cls.lent_slot_ids[k].push_back(id);
                cls.free_slots.insert(cls.free_slots.begin(), id);
            }
            stats_.slots += count;
            added[loan.rank] += std::uint64_t(count) * cls.slot_bytes;
            tier_->set_free(cls.pool_id, std::uint32_t(cls.free_slots.size()));
        }
    }
    loans_.assign(loans.begin(), loans.end());
    for (const auto& [rank, count] : lent_by_rank) { holding_[rank] = 1; }
    return added;
}

void ExpertCache::vacate(std::size_t index, std::uint32_t, std::uint32_t, std::uint32_t) {
    (void)index;
}

namespace {

template <class IsOwn>
void vacate_slots(ExpertTier& tier, std::size_t index, std::uint32_t pool_id,
                  std::uint64_t slot_bytes, std::span<const std::int32_t> leaving_slots,
                  std::span<const std::int32_t> own_slots, IsOwn&& is_own,
                  std::vector<std::int32_t>& free_slots,
                  std::vector<std::int32_t>& slot_of,
                  std::vector<std::int32_t>& expert_of,
                  const std::vector<unsigned char>& pending,
                  auto&& slot_base, auto&& point_slot, auto&& point_device,
                  cudaStream_t stream, bool& dirty, auto&& upload_layer) {
    const auto score = [&](std::int32_t expert) { return tier.score(index, expert); };
    std::unordered_set<std::int32_t> leaving_set(leaving_slots.begin(), leaving_slots.end());
    std::vector<std::int32_t> leaving;
    for (const auto slot : leaving_slots) {
        if (expert_of[std::size_t(slot)] >= 0) { leaving.push_back(expert_of[std::size_t(slot)]); }
        expert_of[std::size_t(slot)] = -1;
    }
    std::stable_sort(leaving.begin(), leaving.end(),
                     [&](std::int32_t a, std::int32_t b) { return score(a) > score(b); });
    std::vector<std::int32_t> rest, own_free, colder;
    for (const auto slot : free_slots) {
        if (is_own(slot)) {
            own_free.push_back(slot);
        } else if (!leaving_set.contains(slot)) {
            rest.push_back(slot);
        }
    }
    for (const auto slot : own_slots) {
        if (!is_own(slot)) { continue; }
        const auto expert = expert_of[std::size_t(slot)];
        if (expert >= 0 && !pending[std::size_t(expert)]) { colder.push_back(slot); }
    }
    std::stable_sort(colder.begin(), colder.end(), [&](std::int32_t a, std::int32_t b) {
        return score(expert_of[std::size_t(a)]) < score(expert_of[std::size_t(b)]);
    });
    std::size_t next = 0;
    for (const auto expert : leaving) {
        const auto from = slot_of[std::size_t(expert)];
        std::int32_t to = -1;
        if (!own_free.empty()) {
            to = own_free.back();
            own_free.pop_back();
        } else if (next < colder.size() &&
                   score(expert_of[std::size_t(colder[next])]) < score(expert)) {
            to                                = colder[next++];
            const auto victim                 = expert_of[std::size_t(to)];
            slot_of[std::size_t(victim)]      = -1;
            point_device(victim);
            tier.set(index, victim, ExpertTier::State::Out);
        }
        if (to < 0) {
            slot_of[std::size_t(expert)] = -1;
            point_device(expert);
            tier.set(index, expert, ExpertTier::State::Out);
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(slot_base(to), slot_base(from), slot_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
        slot_of[std::size_t(expert)] = to;
        expert_of[std::size_t(to)]   = expert;
        point_slot(expert, to);
    }
    free_slots = std::move(rest);
    free_slots.insert(free_slots.end(), own_free.begin(), own_free.end());
    if (dirty) { upload_layer(); }
    tier.set_free(pool_id, std::uint32_t(free_slots.size()));
}

} // namespace

void ExpertCache::refill(std::size_t, std::uint32_t, std::uint32_t) {}

void ExpertCache::make_elastic() {
    std::lock_guard lock(mutex_);
    if (!loans_.empty() || elastic()) {
        throw std::logic_error("expert cache: made elastic once, before lending buffers");
    }
    elastic_.resize(device_.size());
    for (std::size_t rank = 0; rank < device_.size(); ++rank) {
        std::vector<std::size_t> members;
        for (std::size_t index = 0; index < layers_.size(); ++index) {
            const Layer& layer = layers_[index];
            if (layer.banks.rank != rank) { continue; }
            if (layer.extra_base != nullptr) {
                throw std::logic_error("expert cache: make_elastic after grow");
            }
            if (layer.slots < layer.movable()) { members.push_back(index); }
        }
        if (members.empty()) { continue; }
        RankBinding bind(device_, rank);
        const int device          = device_.rank(rank).device;
        const std::uint64_t g     = vmm::granularity(device);
        std::uint64_t region_size = 0;
        if (g == 0) {
            throw std::invalid_argument("expert cache: the device lacks virtual memory");
        }
        std::vector<std::uint64_t> layer_first(layers_.size(), 0);
        std::vector<std::uint64_t> layer_end(layers_.size(), 0);
        for (const auto index : members) {
            Layer& layer              = layers_[index];
            layer_first[index]        = region_size;
            std::uint64_t layer_bytes = 0;
            for (auto& cls : layer.classes) {
                if (cls.base_slots >= cls.movable) { continue; }
                cls.extra_slots = std::uint32_t(cls.movable) - cls.base_slots;
                cls.extra_at    = region_size + layer_bytes;
                layer_bytes += std::uint64_t(cls.extra_slots) * cls.slot_bytes;
                layer.extra_slots += cls.extra_slots;
            }
            region_size += (layer_bytes + g - 1) / g * g;
            layer_end[index] = region_size;
        }
        Elastic& own = elastic_[rank];
        own.region   = GrowableRegion(region_size, {.device = device});
        for (const auto index : members) {
            Layer& layer             = layers_[index];
            layer.extra_base         = static_cast<std::byte*>(own.region.data()) + layer_first[index];
            layer.extra_region_bytes = layer_end[index] - layer_first[index];
            for (auto& cls : layer.classes) { cls.extra_slot_ids.reserve(cls.extra_slots); }
        }
        // Encode (layer << 4) | cls (kMaxClasses == 4 <= 16).
        std::vector<std::uint32_t> left(layers_.size() * kMaxClasses, 0);
        auto left_at = [&](std::size_t l, std::size_t c) -> std::uint32_t& {
            return left[l * kMaxClasses + c];
        };
        auto pack = [](std::size_t l, std::size_t c) {
            return std::uint32_t((l << 4) | c);
        };
        std::size_t texts = 0;
        for (const auto index : members) {
            texts += index != mtp_;
            for (std::size_t c = 0; c < layers_[index].classes.size(); ++c) {
                left_at(index, c) = layers_[index].classes[c].extra_slots;
            }
        }
        std::vector<std::uint32_t> text;
        if (!profile_.empty()) {
            std::vector<std::tuple<double, std::uint64_t, std::uint32_t>> pairs;
            for (const auto index : members) {
                if (index == mtp_) { continue; }
                const Layer& layer = layers_[index];
                for (std::size_t c = 0; c < layer.classes.size(); ++c) {
                    const auto& cls = layer.classes[c];
                    if (cls.extra_slots == 0) { continue; }
                    std::vector<std::uint64_t> counts;
                    counts.reserve(cls.members.size());
                    for (const std::size_t e : cls.members) {
                        counts.push_back(profile_[index][e]);
                    }
                    std::sort(counts.begin(), counts.end(), std::greater<>());
                    const double inv = cls.slot_bytes > 0 ? 1.0 / double(cls.slot_bytes) : 0.0;
                    for (std::size_t j = cls.base_slots; j < counts.size() && counts[j] > 0; ++j) {
                        pairs.emplace_back(double(counts[j]) * inv, counts[j], pack(index, c));
                    }
                }
            }
            std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
                if (std::get<0>(a) != std::get<0>(b)) { return std::get<0>(a) > std::get<0>(b); }
                return std::get<1>(a) > std::get<1>(b);
            });
            for (const auto& [d, cnt, code] : pairs) {
                const auto l = std::size_t(code >> 4);
                const auto c = std::size_t(code & 15U);
                if (left_at(l, c) == 0) { continue; }
                --left_at(l, c);
                text.push_back(code);
            }
        }
        for (bool placed = true; placed;) {
            placed = false;
            for (const auto index : members) {
                if (index == mtp_) { continue; }
                for (std::size_t c = 0; c < layers_[index].classes.size(); ++c) {
                    if (left_at(index, c) == 0) { continue; }
                    --left_at(index, c);
                    text.push_back(pack(index, c));
                    placed = true;
                }
            }
        }
        std::vector<std::uint32_t> mtp_codes;
        if (mtp_ < layers_.size() && layers_[mtp_].banks.rank == rank) {
            for (bool placed = true; placed;) {
                placed = false;
                for (std::size_t c = 0; c < layers_[mtp_].classes.size(); ++c) {
                    if (left_at(mtp_, c) == 0) { continue; }
                    --left_at(mtp_, c);
                    mtp_codes.push_back(pack(mtp_, c));
                    placed = true;
                }
            }
        }
        std::size_t mi = 0;
        for (std::size_t i = 0; i < text.size(); ++i) {
            own.order.push_back(text[i]);
            if (mi < mtp_codes.size() && (i + 1) % std::max<std::size_t>(texts, 1) == 0) {
                own.order.push_back(mtp_codes[mi++]);
            }
        }
        own.order.insert(own.order.end(), mtp_codes.begin() + std::ptrdiff_t(mi), mtp_codes.end());
        // Slot addresses in each layer follow the order that layer's slots appear in own.order.
        // Expanding a prefix of own.order therefore backs a contiguous byte prefix inside every
        // layer's elastic region: mapped granules are not stranded after each class's prefix.
        std::vector<std::uint64_t> layer_cursor(layers_.size(), 0);
        for (const auto code : own.order) {
            const std::size_t l = std::size_t(code >> 4);
            const std::size_t c = std::size_t(code & 15U);
            Layer& layer        = layers_[l];
            auto& cls           = layer.classes[c];
            const auto id       = layer.add_slot(std::uint32_t(c),
                                                 layer.extra_base + layer_cursor[l]);
            cls.extra_slot_ids.push_back(id);
            layer_cursor[l] += cls.slot_bytes;
        }
    }
}

std::uint64_t ExpertCache::base_bytes(std::size_t rank) const {
    std::uint64_t bytes = 0;
    for (const Layer& layer : layers_) {
        if (layer.banks.rank == rank) { bytes += layer.storage.bytes; }
    }
    return bytes;
}

std::uint64_t ExpertCache::elastic_bytes(std::size_t rank) const {
    std::lock_guard lock(mutex_);
    return rank < elastic_.size() ? elastic_[rank].region.mapped_bytes() : 0;
}

std::uint64_t ExpertCache::expand(std::size_t rank, std::uint64_t bytes, bool refilled) {
    std::lock_guard lock(mutex_);
    if (rank >= elastic_.size() || !elastic_[rank].region) { return 0; }
    Elastic& own          = elastic_[rank];
    const std::uint64_t g = own.region.granule();
    RankBinding bind(device_, rank);
    const auto* region_base = static_cast<const std::byte*>(own.region.data());
    const std::uint64_t before = own.region.mapped_bytes();
    const std::size_t stride   = kMaxClasses;
    // Granules already mapped are those touched by live slots. Each layer's live elastic slots
    // form a contiguous byte prefix of its region, in own.order occurrence order.
    std::unordered_set<std::uint64_t> mapped;
    for (const Layer& layer : layers_) {
        for (const auto& cls : layer.classes) {
            if (cls.extra_live == 0) { continue; }
            for (std::uint32_t i = 0; i < cls.extra_live; ++i) {
                const std::byte* base = layer.slot_base(cls.extra_slot_ids[i]);
                const auto offset     = std::uint64_t(base - region_base);
                const auto end        = offset + std::uint64_t(cls.slot_bytes);
                for (auto gi = offset / g; gi <= (end - 1) / g; ++gi) { mapped.insert(gi); }
            }
        }
    }
    std::vector<std::uint32_t> more;
    std::vector<std::uint64_t> newly;
    for (std::uint64_t budget = bytes;; budget /= 2) {
        more.assign(layers_.size() * stride, 0);
        newly.clear();
        std::unordered_set<std::uint64_t> planned = mapped;
        std::size_t at     = own.taken;
        std::uint64_t left = budget;
        for (; at < own.order.size(); ++at) {
            const auto code          = own.order[at];
            const std::size_t index  = std::size_t(code >> 4);
            const std::size_t c      = std::size_t(code & 15U);
            const Layer& layer       = layers_[index];
            const auto& cls          = layer.classes[c];
            const std::uint32_t live = cls.extra_live + more[index * stride + c];
            const std::byte* base    = layer.slot_base(cls.extra_slot_ids[live]);
            const auto offset        = std::uint64_t(base - region_base);
            const auto end           = offset + std::uint64_t(cls.slot_bytes);
            std::uint64_t cost = 0;
            std::vector<std::uint64_t> add_granules;
            for (auto gi = offset / g; gi <= (end - 1) / g; ++gi) {
                if (planned.insert(gi).second) {
                    cost += g;
                    add_granules.push_back(gi);
                }
            }
            if (cost > left) { break; }
            left -= cost;
            for (const auto gi : add_granules) { newly.push_back(gi); }
            ++more[index * stride + c];
        }
        if (at == own.taken) { return 0; }
        bool backed = true;
        for (const auto gi : newly) {
            if (!own.region.map(std::size_t(gi * g), std::size_t(g))) {
                backed = false;
                break;
            }
        }
        if (backed) {
            own.taken = at;
            break;
        }
        for (const auto gi : newly) { own.region.unmap(std::size_t(gi * g), std::size_t(g)); }
        if (budget == 0) { return 0; }
    }
    cudaStream_t compute = nullptr;
    std::vector<std::uint64_t> old_live(layers_.size(), 0);
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        const Layer& layer = layers_[index];
        for (const auto& cls : layer.classes) {
            old_live[index] += std::uint64_t(cls.extra_live) * cls.slot_bytes;
        }
    }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        std::uint64_t grow_bytes = 0;
        for (std::size_t c = 0; c < layer.classes.size(); ++c) {
            grow_bytes += std::uint64_t(more[index * stride + c]) * layer.classes[c].slot_bytes;
        }
        if (grow_bytes == 0) { continue; }
        compute = layer.banks.stream;
        CUDA_CHECK(cudaMemsetAsync(layer.extra_base + old_live[index], 0, grow_bytes, compute));
    }
    CUDA_CHECK(cudaEventRecord(handover_[rank], compute));
    CUDA_CHECK(cudaStreamWaitEvent(side_[rank], handover_[rank], 0));
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        for (std::size_t c = 0; c < layer.classes.size(); ++c) {
            const auto add = more[index * stride + c];
            if (add == 0) { continue; }
            auto& cls                = layer.classes[c];
            const std::uint32_t from = cls.extra_live;
            cls.extra_live += add;
            layer.extra_live += add;
            stats_.slots += add;
            std::vector<std::int32_t> fresh_slots(cls.extra_slot_ids.begin() + from,
                                                  cls.extra_slot_ids.begin() + cls.extra_live);
            if (!refilled) {
                for (const auto slot : fresh_slots) {
                    cls.free_slots.insert(cls.free_slots.begin(), slot);
                }
                tier_->set_free(cls.pool_id, std::uint32_t(cls.free_slots.size()));
                continue;
            }
            const auto score = [&](std::int32_t expert) { return tier_->score(index, expert); };
            std::vector<std::int32_t> missing;
            std::vector<unsigned char> picked(layer.experts(), 0);
            if (prompt_continuation_ && index < saved_lent_.size()) {
                for (const std::int32_t expert : saved_lent_[index]) {
                    if (expert >= 0 && std::size_t(expert) < layer.experts() &&
                        layer.class_of[std::size_t(expert)] == c &&
                        layer.slot_of[std::size_t(expert)] < 0 && !picked[std::size_t(expert)]) {
                        picked[std::size_t(expert)] = 1;
                        missing.push_back(expert);
                    }
                }
            }
            const std::size_t saved_n = missing.size();
            const float floor_count =
                post_prompt_boost_passes_ > 0 ? 0.01F : tier_->options().min_count;
            for (const std::size_t e : cls.members) {
                const auto expert = std::int32_t(e);
                if (layer.slot_of[e] < 0 && !picked[e] && tier_->count(index, expert) >= floor_count) {
                    missing.push_back(expert);
                }
            }
            const std::size_t take = std::min(fresh_slots.size(), missing.size());
            if (saved_n < take) {
                std::partial_sort(missing.begin() + std::ptrdiff_t(saved_n),
                                  missing.begin() + std::ptrdiff_t(take), missing.end(),
                                  [&](std::int32_t a, std::int32_t b) { return score(a) > score(b); });
            }
            cudaEvent_t done = nullptr;
            std::vector<ExpertFiles::Item> items;
            std::vector<Copy> located;
            for (std::size_t i = 0; i < take; ++i) {
                const std::int32_t expert          = missing[i];
                const std::int32_t slot            = fresh_slots[i];
                layer.expert_of[std::size_t(slot)] = expert;
                layer.slot_of[std::size_t(expert)] = slot;
                layer.pending[std::size_t(expert)] = 1;
                tier_->set(index, expert, ExpertTier::State::Pending);
                for (int k = 0; k < 3; ++k) {
                    stats_.copied_bytes += std::uint64_t(layer.bank(k).bytes_of(std::size_t(expert)));
                }
                ++stats_.admitted;
                if (!copy_in(layer, expert, slot, side_[rank], items)) {
                    located.push_back({index, expert, slot, nullptr, nullptr});
                    continue;
                }
                if (done == nullptr) { done = take_event(rank); }
                copies_.push_back({index, expert, slot, done, nullptr});
            }
            if (done != nullptr) { CUDA_CHECK(cudaEventRecord(done, side_[rank])); }
            if (!located.empty()) {
                const cudaEvent_t read = take_event(rank);
                const auto loading     = load(rank, std::move(items), read);
                for (Copy& copy : located) {
                    copy.done = read;
                    copy.load = loading;
                    copies_.push_back(copy);
                }
            }
            for (std::size_t i = take; i < fresh_slots.size(); ++i) {
                cls.free_slots.insert(cls.free_slots.begin(), fresh_slots[i]);
            }
            tier_->set_free(cls.pool_id, std::uint32_t(cls.free_slots.size()));
        }
    }
    return own.region.mapped_bytes() - before;
}

std::uint64_t ExpertCache::shrink(std::size_t rank, std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    if (rank >= elastic_.size() || elastic_[rank].taken == 0 || bytes == 0) { return 0; }
    Elastic& own             = elastic_[rank];
    const std::uint64_t g    = own.region.granule();
    const auto* region_base  = static_cast<const std::byte*>(own.region.data());
    const std::size_t stride = kMaxClasses;
    std::unordered_map<std::uint64_t, std::uint32_t> refs;
    for (const Layer& layer : layers_) {
        for (const auto& cls : layer.classes) {
            for (std::uint32_t i = 0; i < cls.extra_live; ++i) {
                const std::byte* base = layer.slot_base(cls.extra_slot_ids[i]);
                const auto offset     = std::uint64_t(base - region_base);
                const auto end        = offset + std::uint64_t(cls.slot_bytes);
                for (auto gi = offset / g; gi <= (end - 1) / g; ++gi) { ++refs[gi]; }
            }
        }
    }
    std::vector<std::uint32_t> less(layers_.size() * stride, 0);
    std::uint64_t freed = 0;
    std::vector<std::uint64_t> freed_granules;
    while (own.taken > 0 && freed < bytes) {
        const auto code          = own.order[--own.taken];
        const std::size_t index  = std::size_t(code >> 4);
        const std::size_t c      = std::size_t(code & 15U);
        const auto& layer        = layers_[index];
        const auto& cls          = layer.classes[c];
        const std::uint32_t live = cls.extra_live - less[index * stride + c];
        const std::byte* base    = layer.slot_base(cls.extra_slot_ids[live - 1]);
        const auto offset        = std::uint64_t(base - region_base);
        const auto end           = offset + std::uint64_t(cls.slot_bytes);
        for (auto gi = offset / g; gi <= (end - 1) / g; ++gi) {
            const auto it = refs.find(gi);
            if (it != refs.end()) {
                if (--it->second == 0) {
                    freed += g;
                    freed_granules.push_back(gi);
                    refs.erase(it);
                }
            }
        }
        ++less[index * stride + c];
    }
    RankBinding bind(device_, rank);
    const std::uint64_t before = own.region.mapped_bytes();
    wait_side(rank);
    land();
    cudaStream_t compute = nullptr;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        for (std::size_t c = 0; c < layer.classes.size(); ++c) {
            const auto drop_n = less[index * stride + c];
            if (drop_n == 0) { continue; }
            compute                  = layer.banks.stream;
            auto& cls                = layer.classes[c];
            const std::uint32_t keep = cls.extra_live - drop_n;
            std::vector<std::int32_t> leaving(cls.extra_slot_ids.begin() + keep,
                                              cls.extra_slot_ids.begin() + cls.extra_live);
            std::vector<std::int32_t> own_slots = cls.base_slot_ids;
            own_slots.insert(own_slots.end(), cls.extra_slot_ids.begin(),
                             cls.extra_slot_ids.begin() + keep);
            std::unordered_set<std::int32_t> own_set(own_slots.begin(), own_slots.end());
            vacate_slots(
                *tier_, index, cls.pool_id, cls.slot_bytes, leaving, own_slots,
                [&](std::int32_t s) { return own_set.contains(s); }, cls.free_slots,
                layer.slot_of, layer.expert_of, layer.pending,
                [&](std::int32_t s) { return layer.slot_base(s); },
                [&](std::int32_t e, std::int32_t s) { layer.point_slot(e, s); },
                [&](std::int32_t e) { layer.point_device(e); }, compute, layer.dirty,
                [&] { upload(layer, compute); });
            cls.extra_live = keep;
            layer.extra_live -= drop_n;
            stats_.slots -= drop_n;
        }
    }
    CUDA_CHECK(ninfer::wait_for_stream(compute));
    for (const auto gi : freed_granules) {
        own.region.unmap(std::size_t(gi * g), std::size_t(g));
    }
    return before - own.region.mapped_bytes();
}

void ExpertCache::reclaim(std::size_t rank, cudaStream_t transfer) {
    std::lock_guard lock(mutex_);
    if (rank >= holding_.size() || !holding_[rank]) { return; }
    RankBinding bind(device_, rank);
    wait_side(rank);
    land();
    cudaStream_t compute     = nullptr;
    const bool capture_saved = !saved_lent_captured_;
    if (capture_saved) { saved_lent_.assign(layers_.size(), {}); }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (layer.banks.rank != rank || !layer.has_lent()) { continue; }
        compute = layer.banks.stream;
        for (std::size_t c = 0; c < layer.classes.size(); ++c) {
            auto& cls = layer.classes[c];
            std::vector<std::int32_t> leaving;
            for (const auto& block : cls.lent_slot_ids) {
                leaving.insert(leaving.end(), block.begin(), block.end());
            }
            if (leaving.empty()) { continue; }
            if (capture_saved) {
                auto& dst = saved_lent_[index];
                for (const auto slot : leaving) {
                    const auto e = layer.expert_of[std::size_t(slot)];
                    if (e >= 0) { dst.push_back(e); }
                }
            }
            std::vector<std::int32_t> own_slots = cls.base_slot_ids;
            own_slots.insert(own_slots.end(), cls.extra_slot_ids.begin(),
                             cls.extra_slot_ids.begin() + cls.extra_live);
            std::unordered_set<std::int32_t> own_set(own_slots.begin(), own_slots.end());
            vacate_slots(
                *tier_, index, cls.pool_id, cls.slot_bytes, leaving, own_slots,
                [&](std::int32_t s) { return own_set.contains(s); }, cls.free_slots,
                layer.slot_of, layer.expert_of, layer.pending,
                [&](std::int32_t s) { return layer.slot_base(s); },
                [&](std::int32_t e, std::int32_t s) { layer.point_slot(e, s); },
                [&](std::int32_t e) { layer.point_device(e); }, compute, layer.dirty,
                [&] { upload(layer, compute); });
        }
        if (capture_saved) {
            auto& dst = saved_lent_[index];
            std::stable_sort(dst.begin(), dst.end(), [&](std::int32_t a, std::int32_t b) {
                return tier_->count(index, a) > tier_->count(index, b);
            });
        }
    }
    if (capture_saved) { saved_lent_captured_ = true; }
    if (compute != nullptr) {
        CUDA_CHECK(cudaEventRecord(handover_[rank], compute));
        CUDA_CHECK(cudaStreamWaitEvent(transfer, handover_[rank], 0));
    }
    holding_[rank] = 0;
}

void ExpertCache::give_back(std::size_t rank, cudaStream_t transfer) {
    std::lock_guard lock(mutex_);
    if (rank >= holding_.size() || holding_[rank] || loans_.empty()) { return; }
    RankBinding bind(device_, rank);
    cudaStream_t compute = nullptr;
    for (const Layer& layer : layers_) {
        if (layer.banks.rank == rank) { compute = layer.banks.stream; }
    }
    if (compute != nullptr) {
        CUDA_CHECK(cudaEventRecord(handover_[rank], transfer));
        CUDA_CHECK(cudaStreamWaitEvent(compute, handover_[rank], 0));
        for (const Loan& loan : loans_) {
            if (loan.rank == rank) { CUDA_CHECK(cudaMemsetAsync(loan.base, 0, loan.bytes, compute)); }
        }
        CUDA_CHECK(cudaEventRecord(handover_[rank], compute));
        CUDA_CHECK(cudaStreamWaitEvent(side_[rank], handover_[rank], 0));
    }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (layer.banks.rank != rank || !layer.has_lent()) { continue; }
        for (std::size_t c = 0; c < layer.classes.size(); ++c) {
            auto& cls = layer.classes[c];
            std::vector<std::int32_t> fresh_slots;
            for (const auto& block : cls.lent_slot_ids) {
                fresh_slots.insert(fresh_slots.end(), block.begin(), block.end());
            }
            if (fresh_slots.empty()) { continue; }
            const auto score = [&](std::int32_t expert) { return tier_->score(index, expert); };
            std::vector<std::int32_t> missing;
            std::vector<unsigned char> picked(layer.experts(), 0);
            if (prompt_continuation_ && index < saved_lent_.size()) {
                for (const std::int32_t expert : saved_lent_[index]) {
                    if (expert >= 0 && std::size_t(expert) < layer.experts() &&
                        layer.class_of[std::size_t(expert)] == c &&
                        layer.slot_of[std::size_t(expert)] < 0 && !picked[std::size_t(expert)]) {
                        picked[std::size_t(expert)] = 1;
                        missing.push_back(expert);
                    }
                }
            }
            const std::size_t saved_n = missing.size();
            const float floor_count =
                post_prompt_boost_passes_ > 0 ? 0.01F : tier_->options().min_count;
            for (const std::size_t e : cls.members) {
                const auto expert = std::int32_t(e);
                if (layer.slot_of[e] < 0 && !picked[e] &&
                    tier_->count(index, expert) >= floor_count) {
                    missing.push_back(expert);
                }
            }
            const std::size_t take = std::min(fresh_slots.size(), missing.size());
            if (saved_n < take) {
                std::partial_sort(missing.begin() + std::ptrdiff_t(saved_n),
                                  missing.begin() + std::ptrdiff_t(take), missing.end(),
                                  [&](std::int32_t a, std::int32_t b) { return score(a) > score(b); });
            }
            cudaEvent_t done = nullptr;
            std::vector<ExpertFiles::Item> items;
            std::vector<Copy> located;
            for (std::size_t i = 0; i < take; ++i) {
                const std::int32_t expert          = missing[i];
                const std::int32_t slot            = fresh_slots[i];
                layer.expert_of[std::size_t(slot)] = expert;
                layer.slot_of[std::size_t(expert)] = slot;
                layer.pending[std::size_t(expert)] = 1;
                tier_->set(index, expert, ExpertTier::State::Pending);
                for (int k = 0; k < 3; ++k) {
                    stats_.copied_bytes += std::uint64_t(layer.bank(k).bytes_of(std::size_t(expert)));
                }
                ++stats_.admitted;
                if (!copy_in(layer, expert, slot, side_[rank], items)) {
                    located.push_back({index, expert, slot, nullptr, nullptr});
                    continue;
                }
                if (done == nullptr) { done = take_event(rank); }
                copies_.push_back({index, expert, slot, done, nullptr});
            }
            if (done != nullptr) { CUDA_CHECK(cudaEventRecord(done, side_[rank])); }
            if (!located.empty()) {
                const cudaEvent_t read = take_event(rank);
                const auto loading     = load(rank, std::move(items), read);
                for (Copy& copy : located) {
                    copy.done = read;
                    copy.load = loading;
                    copies_.push_back(copy);
                }
            }
            for (std::size_t i = take; i < fresh_slots.size(); ++i) {
                cls.free_slots.insert(cls.free_slots.begin(), fresh_slots[i]);
            }
            tier_->set_free(cls.pool_id, std::uint32_t(cls.free_slots.size()));
        }
    }
    holding_[rank] = 1;
}

void ExpertCache::set_bg_options(ExpertCacheBgOptions options) {
    std::lock_guard lock(mutex_);
    bg_ = options;
}

ExpertCacheBgOptions ExpertCache::bg_options() const noexcept {
    std::lock_guard lock(mutex_);
    return bg_;
}

void ExpertCache::prompt_phase(bool active, std::uint32_t reused, std::uint32_t total) {
    std::lock_guard lock(mutex_);
    if (prompting_ == active) { return; }
    prompting_ = active;
    if (active) {
        prompt_continuation_   = (total > 0U && double(reused) >= 0.5 * double(total));
        saved_lent_captured_   = false;
        pending_prompt_active_ = false;
        for (auto& acc : pending_prompt_counts_) { acc.clear(); }
    } else {
        if (!prompt_continuation_ && pending_prompt_active_) {
            for (std::size_t i = 0; i < layers_.size(); ++i) {
                if (i == mtp_ || i >= pending_prompt_counts_.size() ||
                    pending_prompt_counts_[i].empty()) {
                    continue;
                }
                tier_->prompt(i, std::span(pending_prompt_counts_[i].data(),
                                           pending_prompt_counts_[i].size()),
                              8.0F);
            }
        }
        pending_prompt_active_ = false;
        for (auto& acc : pending_prompt_counts_) { acc.clear(); }
        post_prompt_boost_passes_ = 24;
    }
}

} // namespace ninfer::models::qwen4_exp
