// Dynamic pinned-RAM expert cache (HostTier) with multi-size-class pools,
// THP-backed zero-copy O_DIRECT staging, and score-gated LFU+recency / fixed S3-FIFO.

#include "core/host_expert_cache.h"
#include "core/replay_capture.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

#if defined(__linux__)
#    include <sys/mman.h>
#endif

namespace ninfer {
namespace {

constexpr std::uint8_t kQueueFree  = 0;
constexpr std::uint8_t kQueueSmall = 1;
constexpr std::uint8_t kQueueMain  = 2;
constexpr std::uint8_t kMaxFreq    = 3;
// Contiguous ~1 GiB THP slabs (capped <= 1 GiB so each slab maps 1:1 to a Linux io_uring
// IORING_REGISTER_BUFFERS iovec with zero cross-slab slots, cutting THP rounding waste from
// 128 MiB down to ~8 MiB -> +29..30 HostTier slots at 0 extra RAM).
constexpr std::size_t kChunkTarget = (std::size_t(1022) << 20);

std::size_t round_up_4k(std::size_t x) noexcept {
    return ((x + HostExpertCache::kDirectAlign - 1) / HostExpertCache::kDirectAlign) *
           HostExpertCache::kDirectAlign;
}

float parse_env_float(const char* name, float def, float lo, float hi) noexcept {
    const char* s = std::getenv(name);
    if (!s || !s[0]) { return def; }
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || !std::isfinite(v)) { return def; }
    return std::max(lo, std::min(hi, v));
}

bool parse_env_bool(const char* name, bool def) noexcept {
    const char* s = std::getenv(name);
    if (!s || !s[0]) { return def; }
    return std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "on") == 0;
}

struct Chunk {
    std::byte* base        = nullptr;
    std::size_t bytes      = 0;
    std::size_t first_slot = 0;
    std::size_t slot_count = 0;
    bool mmap_thp          = false;
};

struct Slot {
    std::byte* base    = nullptr;
    std::int32_t key   = -1;
    std::uint64_t epoch = 0;
    std::uint64_t last_hit = 0;
    std::int32_t prev  = -1;
    std::int32_t next  = -1;
    std::uint8_t queue = kQueueFree;
    std::uint8_t freq  = 0;
    bool valid         = false;
    bool staging       = false;
    bool round_pin     = false;
    std::uint16_t pref_pins = 0;
    std::array<std::uint32_t, HostExpertCache::kMaxBlobs> prefix{};
};

struct GhostEntry {
    std::int32_t key = -1;
    std::uint64_t ts = 0;
};

bool alloc_pinned_chunk(std::size_t raw_bytes, bool prefer_thp, Chunk& out) noexcept {
#if defined(__linux__)
    if (prefer_thp) {
        const std::size_t map_bytes = (raw_bytes + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
        void* ptr = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr != MAP_FAILED) {
            (void)::madvise(ptr, map_bytes, MADV_HUGEPAGE);
            // Fault pages in before registering so THP allocates 2 MiB frames up front.
            auto* b = static_cast<std::uint8_t*>(ptr);
            for (std::size_t off = 0; off < map_bytes; off += (2ULL << 20)) { b[off] = 0; }
            if (cudaHostRegister(ptr, map_bytes, cudaHostRegisterDefault) == cudaSuccess) {
                out.base = static_cast<std::byte*>(ptr);
                out.bytes = map_bytes;
                out.mmap_thp = true;
                return true;
            }
            (void)cudaGetLastError();
            ::munmap(ptr, map_bytes);
        }
    }
#else
    (void)prefer_thp;
#endif
    void* raw_ptr = nullptr;
    if (cudaHostAlloc(&raw_ptr, raw_bytes, cudaHostAllocDefault) == cudaSuccess) {
        out.base = static_cast<std::byte*>(raw_ptr);
        out.bytes = raw_bytes;
        out.mmap_thp = false;
        return true;
    }
    (void)cudaGetLastError();
    return false;
}

} // namespace

struct HostExpertCache::Pool {
    mutable std::mutex mu;
    std::size_t replay_index = 0; // observational sidecar identity; no policy effect
    std::size_t num_layers  = 0;
    std::size_t max_experts = 0;
    std::size_t blob_count  = 0;
    std::array<std::size_t, kMaxBlobs> blob_cap{};
    std::array<std::size_t, kMaxBlobs> blob_off{};
    std::size_t slot_stride    = 0;
    std::uint64_t pinned_bytes = 0;
    bool using_thp             = false;
    bool score_policy          = true;
    bool slru_policy           = false;
    bool demote_to_main        = true;
    std::size_t ghost_div      = 4;
    std::size_t prot_target    = 0;
    std::size_t prot_target_narrow = 0;
    std::size_t prot_target_wide   = 0;
    float score_decay          = 0.996F;
    float hysteresis           = 1.10F;
    float min_admit_score      = 0.0F;

    std::vector<Chunk> chunks;
    std::vector<Slot> slots;
    std::vector<std::int32_t> index;
    std::unique_ptr<std::atomic<std::uint8_t>[]> present_bits;
    std::vector<float> scores;
    std::vector<std::uint64_t> last_seen;
    std::uint64_t pass_clock = 1;

    // Cached coldest resident slots for fast O(1) amortized victim selection in score policy.
    std::vector<std::pair<float, std::int32_t>> cold_buf;
    std::size_t cold_cursor = 0;

    std::array<std::int32_t, 3> head{-1, -1, -1};
    std::array<std::int32_t, 3> tail{-1, -1, -1};
    std::array<std::size_t, 3> qcount{0, 0, 0};
    std::size_t small_target = 0;

    std::vector<GhostEntry> ghost;
    std::uint64_t ghost_clock = 0;
    std::uint64_t cur_epoch   = 1;
    std::vector<std::int32_t> round_pinned;

    std::uint64_t hits             = 0;
    std::uint64_t misses           = 0;
    std::uint64_t inserts          = 0;
    std::uint64_t evictions        = 0;
    std::uint64_t ghost_hits       = 0;
    std::uint64_t rejected_inserts = 0;
    std::uint64_t vram_releases    = 0;

    Pool(std::uint64_t budget_bytes, std::size_t n_layers, std::size_t max_exp,
         std::span<const std::uint64_t> blob_bytes, bool use_score_policy, bool use_slru_policy,
         bool prefer_thp)
        : num_layers(n_layers), max_experts(max_exp), blob_count(blob_bytes.size()),
          score_policy(use_score_policy), slru_policy(use_slru_policy) {
        score_decay     = parse_env_float("NINFER_HOST_DECAY", 0.994F, 0.90F, 0.9999F);
        hysteresis      = parse_env_float("NINFER_HOST_HYSTERESIS", 1.05F, 0.50F, 5.00F);
        min_admit_score = parse_env_float("NINFER_HOST_MIN_SCORE", 0.0F, 0.0F, 100.0F);
        // S3-FIFO demote_to_main adapted from chonk.cpp (donor-v242 5385768b,
        // new/src/chonk/moe-cache-lru.h:345-354, MIT): VRAM-demoted victims enter Main rather
        // than Small when enabled (default 1).
        demote_to_main  = parse_env_bool("NINFER_HOST_DEMOTE_MAIN", true);
        if (const char* gd = std::getenv("NINFER_HOST_GHOST_DIV"); gd && gd[0]) {
            char* end = nullptr;
            const long v = std::strtol(gd, &end, 10);
            if (end != gd && v >= 1 && v <= 64) { ghost_div = std::size_t(v); }
        }
        if (blob_count == 0 || blob_count > kMaxBlobs || num_layers == 0 || max_experts == 0) {
            return;
        }
        std::size_t off = 0;
        for (std::size_t b = 0; b < blob_count; ++b) {
            // Exact O_DIRECT cover: prefix in [0, 4095], total bytes <= bytes + 4095 rounded up to 4096.
            const std::size_t cap = round_up_4k(std::size_t(blob_bytes[b]) + kDirectAlign - 1);
            blob_off[b] = off;
            blob_cap[b] = cap;
            off += cap;
        }
        slot_stride = round_up_4k(off);
        if (slot_stride == 0 || budget_bytes < slot_stride) { return; }

        const std::size_t target_slots = static_cast<std::size_t>(budget_bytes / slot_stride);
        const std::size_t slots_per_chunk = std::max<std::size_t>(1, kChunkTarget / slot_stride);

        std::size_t allocated_slots = 0;
        std::size_t thp_chunks = 0;
        const std::size_t thp_align = prefer_thp ? (std::size_t(2) << 20) : kDirectAlign;
        while (allocated_slots < target_slots && pinned_bytes < budget_bytes) {
            const std::size_t rem_budget = static_cast<std::size_t>(budget_bytes - pinned_bytes);
            std::size_t want = std::min(slots_per_chunk, target_slots - allocated_slots);
            while (want > 0) {
                const std::size_t raw = want * slot_stride + kDirectAlign;
                const std::size_t rounded = ((raw + thp_align - 1) / thp_align) * thp_align;
                if (rounded <= rem_budget) { break; }
                --want;
            }
            if (want == 0) { break; }
            const std::size_t raw_bytes = want * slot_stride + kDirectAlign;
            Chunk ch{};
            ch.first_slot = allocated_slots;
            ch.slot_count = want;
            if (!alloc_pinned_chunk(raw_bytes, prefer_thp, ch)) {
                if (want > 1) {
                    const std::size_t half = want / 2;
                    ch.slot_count = half;
                    if (alloc_pinned_chunk(half * slot_stride + kDirectAlign, prefer_thp, ch)) {
                        if (ch.mmap_thp) { ++thp_chunks; }
                        chunks.push_back(ch);
                        allocated_slots += half;
                        pinned_bytes += ch.bytes;
                        continue;
                    }
                }
                break;
            }
            if (ch.mmap_thp) { ++thp_chunks; }
            chunks.push_back(ch);
            allocated_slots += want;
            pinned_bytes += ch.bytes;
        }
        using_thp = (thp_chunks > 0);
        if (allocated_slots == 0) { return; }

        slots.resize(allocated_slots);
        for (const auto& ch : chunks) {
            const auto base_addr = reinterpret_cast<std::uintptr_t>(ch.base);
            const auto aligned_addr =
                ((base_addr + kDirectAlign - 1) / kDirectAlign) * kDirectAlign;
            auto* aligned = reinterpret_cast<std::byte*>(aligned_addr);
            for (std::size_t i = 0; i < ch.slot_count; ++i) {
                slots[ch.first_slot + i].base = aligned + i * slot_stride;
            }
        }
        const std::size_t n_keys = num_layers * max_experts;
        index.assign(n_keys, -1);
        present_bits = std::make_unique<std::atomic<std::uint8_t>[]>(n_keys);
        for (std::size_t i = 0; i < n_keys; ++i) { present_bits[i].store(0, std::memory_order_relaxed); }
        scores.assign(n_keys, 0.0F);
        last_seen.assign(n_keys, 0);
        const float small_pct = parse_env_float("NINFER_HOST_SMALL_PCT", 20.0F, 5.0F, 50.0F);
        small_target = std::max<std::size_t>(
            1, static_cast<std::size_t>(double(allocated_slots) * double(small_pct) / 100.0));
        const float prot_pct = parse_env_float("NINFER_HOST_SLRU_PROT_PCT", 70.0F, 10.0F, 95.0F);
        const float wide_prot_pct =
            parse_env_float("NINFER_HOST_SLRU_WIDE_PROT_PCT", 50.0F, 10.0F, 95.0F);
        prot_target_narrow = std::max<std::size_t>(
            1, static_cast<std::size_t>(double(allocated_slots) * double(prot_pct) / 100.0));
        prot_target_wide = std::max<std::size_t>(
            1, static_cast<std::size_t>(double(allocated_slots) * double(wide_prot_pct) / 100.0));
        prot_target = prot_target_narrow;
        // Configurable ghost table sizing adapted from chonk.cpp (donor-v242 5385768b,
        // new/src/chonk/host-tier.cpp:270-308, MIT). Default ghost_div=4 matches M5's
        // force_main=true optimum on Hy4.1 routes.bin (sys-profiler #58: g4=633.9G vs g1=648.1G).
        std::size_t gsize = 64;
        const std::size_t gtarget = std::max<std::size_t>(64, allocated_slots / ghost_div);
        while (gsize < gtarget) { gsize <<= 1; }
        ghost.assign(gsize, GhostEntry{});
        clear();
        if (slru_policy) {
            std::fprintf(stderr,
                         "expert delivery: HostTier SLRU pool slots=%zu prot=%zu (%.0f%%) "
                         "demote_to_main=%d\n",
                         allocated_slots, prot_target, double(prot_pct), int(demote_to_main));
        } else if (!score_policy) {
            std::fprintf(stderr,
                         "expert delivery: HostTier S3-FIFO pool slots=%zu small=%zu (%.0f%%) "
                         "ghost=%zu (div=%zu) demote_to_main=%d\n",
                         allocated_slots, small_target, double(small_pct), gsize, ghost_div,
                         int(demote_to_main));
        }
    }

    ~Pool() {
        for (const auto& ch : chunks) {
            if (!ch.base) { continue; }
#if defined(__linux__)
            if (ch.mmap_thp) {
                (void)cudaHostUnregister(ch.base);
                ::munmap(ch.base, ch.bytes);
                continue;
            }
#endif
            (void)cudaFreeHost(ch.base);
        }
    }

    [[nodiscard]] std::int32_t make_key(std::size_t layer, std::int32_t expert) const noexcept {
        return static_cast<std::int32_t>(layer * max_experts + static_cast<std::size_t>(expert));
    }

    [[nodiscard]] float eff_score(std::int32_t key) const noexcept {
        if (key < 0 || static_cast<std::size_t>(key) >= scores.size()) { return 0.0F; }
        // Base decaying frequency + mild recency tie-breaker for recently active session experts.
        const std::uint64_t age = pass_clock > last_seen[static_cast<std::size_t>(key)]
                                      ? (pass_clock - last_seen[static_cast<std::size_t>(key)])
                                      : 0;
        const float rec = 1.0F / (1.0F + 0.05F * float(age));
        return scores[static_cast<std::size_t>(key)] + 0.25F * rec;
    }

    void q_unlink(std::int32_t s) noexcept {
        auto& sl = slots[static_cast<std::size_t>(s)];
        const std::uint8_t q = sl.queue;
        if (sl.prev >= 0) { slots[static_cast<std::size_t>(sl.prev)].next = sl.next; }
        else { head[q] = sl.next; }
        if (sl.next >= 0) { slots[static_cast<std::size_t>(sl.next)].prev = sl.prev; }
        else { tail[q] = sl.prev; }
        sl.prev = sl.next = -1;
        if (qcount[q] > 0) { --qcount[q]; }
    }

    void q_push_head(std::uint8_t q, std::int32_t s) noexcept {
        auto& sl = slots[static_cast<std::size_t>(s)];
        sl.queue = q;
        sl.prev = -1;
        sl.next = head[q];
        if (head[q] >= 0) { slots[static_cast<std::size_t>(head[q])].prev = s; }
        else { tail[q] = s; }
        head[q] = s;
        ++qcount[q];
    }

    void q_push_tail(std::uint8_t q, std::int32_t s) noexcept {
        auto& sl = slots[static_cast<std::size_t>(s)];
        sl.queue = q;
        sl.prev = tail[q];
        sl.next = -1;
        if (tail[q] >= 0) { slots[static_cast<std::size_t>(tail[q])].next = s; }
        else { head[q] = s; }
        tail[q] = s;
        ++qcount[q];
    }

    static std::size_t hash_key(std::int32_t key) noexcept {
        std::uint64_t x = static_cast<std::uint64_t>(key);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<std::size_t>(x ^ (x >> 31));
    }

    void ghost_insert(std::int32_t key) noexcept {
        if (ghost.empty() || key < 0) { return; }
        const std::size_t mask = ghost.size() - 1;
        const std::size_t h = hash_key(key) & mask;
        std::size_t best = h;
        std::uint64_t oldest = UINT64_MAX;
        for (std::size_t probe = 0; probe < 4; ++probe) {
            const std::size_t idx = (h + probe) & mask;
            if (ghost[idx].key == key || ghost[idx].key < 0) { best = idx; break; }
            if (ghost[idx].ts < oldest) { oldest = ghost[idx].ts; best = idx; }
        }
        ghost[best] = {key, ++ghost_clock};
    }

    bool ghost_take(std::int32_t key) noexcept {
        if (ghost.empty() || key < 0) { return false; }
        const std::size_t mask = ghost.size() - 1;
        const std::size_t h = hash_key(key) & mask;
        for (std::size_t probe = 0; probe < 4; ++probe) {
            const std::size_t idx = (h + probe) & mask;
            if (ghost[idx].key == key) {
                // Consume ghost entry on hit so a cold expert cannot permanently bypass Small.
                ghost[idx].key = -1;
                ghost[idx].ts = 0;
                return true;
            }
        }
        return false;
    }

    void rebuild_cold_buf() noexcept {
        cold_buf.clear();
        cold_cursor = 0;
        cold_buf.reserve(slots.size());
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const auto& sl = slots[i];
            if (!sl.valid || sl.staging || sl.round_pin || sl.pref_pins != 0 || sl.epoch == cur_epoch) { continue; }
            cold_buf.emplace_back(eff_score(sl.key), static_cast<std::int32_t>(i));
        }
        const std::size_t keep = std::min<std::size_t>(cold_buf.size(), 64);
        if (keep < cold_buf.size()) {
            std::nth_element(cold_buf.begin(), cold_buf.begin() + std::ptrdiff_t(keep), cold_buf.end());
            cold_buf.resize(keep);
        }
        std::sort(cold_buf.begin(), cold_buf.end());
    }

    std::int32_t pick_victim_score(std::int32_t cand_key, bool bypass_gate) noexcept {
        if (head[kQueueFree] >= 0) {
            const std::int32_t s = head[kQueueFree];
            q_unlink(s);
            return s;
        }
        const float cand_s = eff_score(cand_key);
        if (!bypass_gate && cand_s < min_admit_score) {
            ++rejected_inserts;
            return -1;
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            while (cold_cursor < cold_buf.size()) {
                const std::int32_t s = cold_buf[cold_cursor].second;
                const auto& sl = slots[static_cast<std::size_t>(s)];
                if (!sl.valid || sl.staging || sl.round_pin || sl.pref_pins != 0 || sl.epoch == cur_epoch) {
                    ++cold_cursor;
                    continue;
                }
                const float vic_s = eff_score(sl.key);
                // If this victim warmed up significantly since snapshot, skip it.
                if (vic_s > cold_buf[cold_cursor].first * 1.15F + 0.5F) {
                    ++cold_cursor;
                    continue;
                }
                if (!bypass_gate && cand_s < vic_s * hysteresis) {
                    ++rejected_inserts;
                    return -1;
                }
                ++cold_cursor;
                auto& mut = slots[static_cast<std::size_t>(s)];
                q_unlink(s);
                if (mut.valid && mut.key >= 0) { index[static_cast<std::size_t>(mut.key)] = -1; present_bits[static_cast<std::size_t>(mut.key)].store(0, std::memory_order_relaxed); }
                mut.valid = false;
                mut.key = -1;
                ++evictions;
                return s;
            }
            rebuild_cold_buf();
            if (cold_buf.empty()) { break; }
        }
        return -1;
    }

    std::int32_t evict_s3fifo() noexcept {
        if (head[kQueueFree] >= 0) {
            const std::int32_t s = head[kQueueFree];
            q_unlink(s);
            return s;
        }
        auto can_evict = [&](const Slot& sl) noexcept {
            return !sl.staging && !sl.round_pin && sl.pref_pins == 0 && sl.epoch != cur_epoch;
        };
        if (qcount[kQueueSmall] >= small_target && head[kQueueSmall] >= 0) {
            const std::size_t limit = qcount[kQueueSmall];
            for (std::size_t step = 0; step < limit && head[kQueueSmall] >= 0; ++step) {
                const std::int32_t s = head[kQueueSmall];
                auto& sl = slots[static_cast<std::size_t>(s)];
                q_unlink(s);
                if (!can_evict(sl)) { q_push_tail(kQueueSmall, s); continue; }
                if (sl.freq > 0) {
                    sl.freq = 0;
                    q_push_tail(kQueueMain, s);
                } else {
                    if (sl.valid && sl.key >= 0) {
                        index[static_cast<std::size_t>(sl.key)] = -1;
                        present_bits[static_cast<std::size_t>(sl.key)].store(0, std::memory_order_relaxed);
                        ghost_insert(sl.key);
                    }
                    sl.valid = false;
                    sl.key = -1;
                    ++evictions;
                    return s;
                }
            }
        }
        if (head[kQueueMain] >= 0) {
            const std::size_t limit = qcount[kQueueMain] * (kMaxFreq + 1);
            for (std::size_t step = 0; step < limit && head[kQueueMain] >= 0; ++step) {
                const std::int32_t s = head[kQueueMain];
                auto& sl = slots[static_cast<std::size_t>(s)];
                q_unlink(s);
                if (!can_evict(sl)) { q_push_tail(kQueueMain, s); continue; }
                if (sl.freq > 0) {
                    --sl.freq;
                    q_push_tail(kQueueMain, s);
                } else {
                    if (sl.valid && sl.key >= 0) {
                        index[static_cast<std::size_t>(sl.key)] = -1;
                        present_bits[static_cast<std::size_t>(sl.key)].store(0, std::memory_order_relaxed);
                    }
                    sl.valid = false;
                    sl.key = -1;
                    ++evictions;
                    return s;
                }
            }
        }
        if (head[kQueueSmall] >= 0) {
            const std::size_t limit = qcount[kQueueSmall];
            for (std::size_t step = 0; step < limit && head[kQueueSmall] >= 0; ++step) {
                const std::int32_t s = head[kQueueSmall];
                auto& sl = slots[static_cast<std::size_t>(s)];
                q_unlink(s);
                if (!can_evict(sl)) { q_push_tail(kQueueSmall, s); continue; }
                if (sl.valid && sl.key >= 0) {
                    index[static_cast<std::size_t>(sl.key)] = -1;
                    present_bits[static_cast<std::size_t>(sl.key)].store(0, std::memory_order_relaxed);
                    ghost_insert(sl.key);
                }
                sl.valid = false;
                sl.key = -1;
                ++evictions;
                return s;
            }
        }
        return -1;
    }

    void slru_cap_protected() noexcept {
        while (qcount[kQueueMain] > prot_target && head[kQueueMain] >= 0) {
            const std::int32_t vic = head[kQueueMain];
            q_unlink(vic);
            q_push_tail(kQueueSmall, vic);
        }
    }

    // 2-segment SLRU eviction: LRU probationary (kQueueSmall) first, then LRU protected
    // (kQueueMain). Matches sys-profiler #58 causal tournament #1 zero-D2H winner (prot=70%).
    std::int32_t evict_slru() noexcept {
        if (head[kQueueFree] >= 0) {
            const std::int32_t s = head[kQueueFree];
            q_unlink(s);
            return s;
        }
        auto can_evict = [&](const Slot& sl) noexcept {
            return !sl.staging && !sl.round_pin && sl.pref_pins == 0 && sl.epoch != cur_epoch;
        };
        for (const std::uint8_t q : {kQueueSmall, kQueueMain}) {
            for (std::int32_t s = head[q]; s >= 0; s = slots[static_cast<std::size_t>(s)].next) {
                auto& sl = slots[static_cast<std::size_t>(s)];
                if (!can_evict(sl)) { continue; }
                q_unlink(s);
                if (sl.valid && sl.key >= 0) {
                    index[static_cast<std::size_t>(sl.key)] = -1;
                    present_bits[static_cast<std::size_t>(sl.key)].store(0, std::memory_order_relaxed);
                }
                sl.valid = false;
                sl.key = -1;
                ++evictions;
                return s;
            }
        }
        return -1;
    }

    void clear() noexcept {
        std::fill(index.begin(), index.end(), -1);
        if (present_bits) { for (std::size_t i = 0; i < index.size(); ++i) { present_bits[i].store(0, std::memory_order_relaxed); } }
        std::fill(ghost.begin(), ghost.end(), GhostEntry{});
        ghost_clock = 0;
        cold_buf.clear();
        cold_cursor = 0;
        round_pinned.clear();
        for (int q = 0; q < 3; ++q) { head[q] = tail[q] = -1; qcount[q] = 0; }
        for (std::size_t i = 0; i < slots.size(); ++i) {
            auto& sl = slots[i];
            sl.key = -1;
            sl.epoch = 0;
            sl.last_hit = 0;
            sl.prev = sl.next = -1;
            sl.freq = 0;
            sl.valid = false;
            sl.staging = false;
            sl.round_pin = false;
            sl.pref_pins = 0;
            q_push_tail(kQueueFree, static_cast<std::int32_t>(i));
        }
    }

    // Caller holds mu when required by the operation being observed.
    void replay_event(std::uint32_t type, const char* op, std::size_t layer, std::int32_t expert,
                      std::int32_t slot = -1, std::int32_t result = -2,
                      std::uint64_t flags = 0) const noexcept {
        auto* writer = replay_capture::Writer::current_.load(std::memory_order_relaxed);
        if (!writer) { return; }
        const Slot* sl = slot >= 0 && static_cast<std::size_t>(slot) < slots.size()
                             ? &slots[static_cast<std::size_t>(slot)] : nullptr;
        const std::int32_t score_key = sl ? sl->key
            : (expert >= 0 && layer < num_layers ? make_key(layer, expert) : -1);
        writer->event(type, writer->context_call(), static_cast<std::uint32_t>(layer),
                      writer->context_aux(),
                      {replay_capture::Field::S("op", op),
                       replay_capture::Field::U("pool", replay_index),
                       replay_capture::Field::I("expert", expert),
                       replay_capture::Field::I("slot", slot),
                       replay_capture::Field::I("result", result),
                       replay_capture::Field::U("flags", flags),
                       replay_capture::Field::I("key", sl ? sl->key : -1),
                       replay_capture::Field::F("score", score_key >= 0 &&
                           static_cast<std::size_t>(score_key) < scores.size()
                           ? scores[static_cast<std::size_t>(score_key)] : 0.0F),
                       replay_capture::Field::U("last_seen", score_key >= 0 &&
                           static_cast<std::size_t>(score_key) < last_seen.size()
                           ? last_seen[static_cast<std::size_t>(score_key)] : 0),
                       replay_capture::Field::U("queue", sl ? sl->queue : 255),
                       replay_capture::Field::I("prev", sl ? sl->prev : -1),
                       replay_capture::Field::I("next", sl ? sl->next : -1),
                       replay_capture::Field::U("epoch", sl ? sl->epoch : 0),
                       replay_capture::Field::U("last_hit", sl ? sl->last_hit : 0),
                       replay_capture::Field::U("freq", sl ? sl->freq : 0),
                       replay_capture::Field::Bool("valid", sl && sl->valid),
                       replay_capture::Field::Bool("staging", sl && sl->staging),
                       replay_capture::Field::Bool("round_pin", sl && sl->round_pin),
                       replay_capture::Field::U("pref_pins", sl ? sl->pref_pins : 0),
                       replay_capture::Field::U("qfree", qcount[kQueueFree]),
                       replay_capture::Field::U("qsmall", qcount[kQueueSmall]),
                       replay_capture::Field::U("qmain", qcount[kQueueMain]),
                       replay_capture::Field::U("prot_target", prot_target),
                       replay_capture::Field::U("cur_epoch", cur_epoch),
                       replay_capture::Field::U("pass_clock", pass_clock)});
    }
};

HostExpertCache::HostExpertCache(std::uint64_t budget_bytes, std::size_t max_experts,
                                 std::span<const std::vector<std::uint64_t>> layer_blob_bytes) {
    const std::size_t n_layers = layer_blob_bytes.size();
    if (n_layers == 0 || max_experts == 0 || budget_bytes == 0) { return; }

    const char* pol = std::getenv("NINFER_HOST_TIER_POLICY");
    score_policy_ = (pol && (std::strcmp(pol, "score") == 0 || std::strcmp(pol, "SCORE") == 0));
    const bool slru_policy =
        (pol && (std::strcmp(pol, "slru") == 0 || std::strcmp(pol, "SLRU") == 0));
    const bool prefer_thp = parse_env_bool("NINFER_HOST_TIER_THP", true);

    struct ClassInfo {
        std::vector<std::uint64_t> blobs;
        std::size_t stride = 0;
        std::size_t layer_count = 0;
    };
    std::vector<ClassInfo> classes;
    layer_pool_.resize(n_layers, 0);

    for (std::size_t li = 0; li < n_layers; ++li) {
        const auto& b = layer_blob_bytes[li];
        std::size_t found = classes.size();
        for (std::size_t c = 0; c < classes.size(); ++c) {
            if (classes[c].blobs == b) { found = c; break; }
        }
        if (found == classes.size()) {
            std::size_t off = 0;
            for (const auto sz : b) { off += round_up_4k(std::size_t(sz) + kDirectAlign - 1); }
            classes.push_back({b, round_up_4k(off), 0});
        }
        layer_pool_[li] = static_cast<std::uint8_t>(found);
        ++classes[found].layer_count;
    }

    double total_weight = 0.0;
    for (const auto& c : classes) {
        total_weight += double(c.layer_count) * double(c.stride);
    }
    if (total_weight <= 0.0) { return; }

    // Non-uniform Pool 0 (large Q6_K-down) vs Pool 1 (small Q4_K-down) byte budget rebalancing
    // (cache-sim #22: 58% large / 42% small saves -4.28 GB SSD at 0 extra RAM). Default 58% when
    // >= 1 GiB HostTier and 2 asymmetric classes; NINFER_HOST_POOL0_PCT=0 restores equal-slots/L.
    float pool0_pct = 0.0F;
    if (classes.size() == 2 && classes[0].stride > classes[1].stride) {
        const char* env = std::getenv("NINFER_HOST_POOL0_PCT");
        if (env && env[0]) {
            pool0_pct = parse_env_float("NINFER_HOST_POOL0_PCT", 0.0F, 0.0F, 85.0F);
        } else if (budget_bytes >= (std::uint64_t(1) << 30)) {
            pool0_pct = 58.0F;
        }
    }

    pools_.reserve(classes.size());
    std::uint64_t remaining = budget_bytes;
    for (std::size_t c = 0; c < classes.size(); ++c) {
        const double w = double(classes[c].layer_count) * double(classes[c].stride);
        const double frac = (pool0_pct >= 15.0F && classes.size() == 2)
                                ? (c == 0 ? double(pool0_pct) / 100.0
                                          : (100.0 - double(pool0_pct)) / 100.0)
                                : (w / total_weight);
        const std::uint64_t share =
            (c + 1 == classes.size())
                ? remaining
                : std::min<std::uint64_t>(remaining, std::uint64_t(double(budget_bytes) * frac));
        remaining -= share;
        auto pool = std::make_unique<Pool>(share, n_layers, max_experts, classes[c].blobs,
                                           score_policy_, slru_policy, prefer_thp);
        pool->replay_index = c;
        total_capacity_ += pool->slots.size();
        pinned_bytes_ += pool->pinned_bytes;
        using_thp_ = using_thp_ || pool->using_thp;
        pools_.push_back(std::move(pool));
    }
}

HostExpertCache::HostExpertCache(std::uint64_t budget_bytes, std::size_t num_layers,
                                 std::size_t max_experts,
                                 std::span<const std::uint64_t> blob_bytes)
    : HostExpertCache(budget_bytes, max_experts,
                      std::vector<std::vector<std::uint64_t>>(
                          num_layers, std::vector<std::uint64_t>(blob_bytes.begin(), blob_bytes.end()))) {}

HostExpertCache::~HostExpertCache() = default;

std::size_t HostExpertCache::capacity() const noexcept { return total_capacity_; }
std::size_t HostExpertCache::pool_count() const noexcept { return pools_.size(); }
std::uint64_t HostExpertCache::pinned_bytes() const noexcept { return pinned_bytes_; }

bool HostExpertCache::has_free(std::size_t layer) const noexcept {
    if (layer >= layer_pool_.size()) { return false; }
    auto& p = *pools_[layer_pool_[layer]];
    std::lock_guard lk(p.mu);
    return p.head[kQueueFree] >= 0;
}

std::size_t HostExpertCache::blob_cap(std::int32_t slot, std::size_t blob_idx) const noexcept {
    if (slot < 0) { return 0; }
    const std::size_t pi = decode_pool(slot);
    if (pi >= pools_.size() || blob_idx >= pools_[pi]->blob_count) { return 0; }
    return pools_[pi]->blob_cap[blob_idx];
}

bool HostExpertCache::contains(std::size_t layer, std::int32_t expert) const noexcept {
    if (layer >= layer_pool_.size() || expert < 0) { return false; }
    const auto& p = *pools_[layer_pool_[layer]];
    std::lock_guard lk(p.mu);
    if (p.slots.empty() || static_cast<std::size_t>(expert) >= p.max_experts) { return false; }
    const std::int32_t ls = p.index[static_cast<std::size_t>(p.make_key(layer, expert))];
    return ls >= 0 && p.slots[static_cast<std::size_t>(ls)].valid;
}

bool HostExpertCache::contains_concurrent(std::size_t layer, std::int32_t expert) const noexcept {
    if (layer >= layer_pool_.size() || expert < 0) { return false; }
    const auto& p = *pools_[layer_pool_[layer]];
    if (!p.present_bits || p.slots.empty() || static_cast<std::size_t>(expert) >= p.max_experts) {
        return false;
    }
    return p.present_bits[static_cast<std::size_t>(p.make_key(layer, expert))].load(
               std::memory_order_relaxed) != 0;
}

void HostExpertCache::seed_scores(const std::vector<std::vector<std::uint64_t>>& counts) noexcept {
    // Scale profile counts to a steady-state sum per layer matching decay (e.g. ~16 / (1 - decay)).
    for (std::size_t li = 0; li < counts.size() && li < layer_pool_.size(); ++li) {
        auto& p = *pools_[layer_pool_[li]];
        if (p.scores.empty()) { continue; }
        double sum = 0.0;
        for (const auto c : counts[li]) { sum += double(c); }
        const float steady = 16.0F / std::max(1e-4F, 1.0F - p.score_decay);
        const float prior_scale = parse_env_float("NINFER_HOST_PRIOR_SCALE", 0.25F, 0.0F, 4.0F);
        const double scale = sum > 0.0 ? (double(steady) * double(prior_scale) / sum) : 0.0;
        const std::size_t ne = std::min(counts[li].size(), p.max_experts);
        for (std::size_t e = 0; e < ne; ++e) {
            const auto key = static_cast<std::size_t>(p.make_key(li, std::int32_t(e)));
            p.scores[key] = float(double(counts[li][e]) * scale);
        }
        p.cold_buf.clear();
        p.cold_cursor = 0;
    }
}

float HostExpertCache::route_score(std::size_t layer, std::int32_t expert) const noexcept {
    if (layer >= layer_pool_.size() || expert < 0) { return 0.0F; }
    const auto& p = *pools_[layer_pool_[layer]];
    if (static_cast<std::size_t>(expert) >= p.max_experts) { return 0.0F; }
    const auto key = static_cast<std::size_t>(p.make_key(layer, expert));
    return key < p.scores.size() ? p.scores[key] : 0.0F;
}

void HostExpertCache::on_route(std::size_t layer, std::int32_t expert, float weight) noexcept {
    if (layer >= layer_pool_.size() || expert < 0) { return; }
    auto& p = *pools_[layer_pool_[layer]];
    if (static_cast<std::size_t>(expert) >= p.max_experts) { return; }
    const auto key = static_cast<std::size_t>(p.make_key(layer, expert));
    p.scores[key] += weight;
    p.last_seen[key] = p.pass_clock;
    p.replay_event(replay_capture::kHostEvent, "on_route", layer, expert, -1, -2, 0);
}

void HostExpertCache::on_pass_end() noexcept {
    for (auto& p : pools_) {
        ++p->pass_clock;
        const float d = p->score_decay;
        for (float& s : p->scores) { s *= d; }
        // Invalidate cold snapshot periodically so scores stay fresh.
        if ((p->pass_clock & 7ULL) == 0) {
            p->cold_buf.clear();
            p->cold_cursor = 0;
        }
        p->replay_event(replay_capture::kHostEvent, "on_pass_end", 0, -1);
    }
}

void HostExpertCache::begin_epoch() noexcept {
    for (auto& p : pools_) {
        std::lock_guard lk(p->mu);
        ++p->cur_epoch;
        p->replay_event(replay_capture::kHostEvent, "begin_epoch", 0, -1);
    }
}

void HostExpertCache::pin_for_rounds(std::int32_t slot) noexcept {
    if (slot < 0) { return; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return; }
    auto& p = *pools_[pi];
    std::lock_guard lk(p.mu);
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size()) { return; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    if (!sl.round_pin) {
        sl.round_pin = true;
        p.round_pinned.push_back(ls);
    }
    const std::int32_t key = sl.key;
    p.replay_event(replay_capture::kHostEvent, "pin_for_rounds",
                   key >= 0 ? static_cast<std::size_t>(key) / p.max_experts : 0,
                   key >= 0 ? key % static_cast<std::int32_t>(p.max_experts) : -1,
                   ls, slot, 1);
}

void HostExpertCache::release_round_pins() noexcept {
    for (auto& p : pools_) {
        std::lock_guard lk(p->mu);
        for (const std::int32_t ls : p->round_pinned) {
            p->slots[static_cast<std::size_t>(ls)].round_pin = false;
        }
        p->round_pinned.clear();
        p->replay_event(replay_capture::kHostEvent, "release_round_pins", 0, -1);
    }
}

void HostExpertCache::pin_pref(std::int32_t slot) noexcept {
    if (slot < 0) { return; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return; }
    auto& p = *pools_[pi];
    std::lock_guard lk(p.mu);
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size()) { return; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    ++sl.pref_pins;
    const std::int32_t key = sl.key;
    p.replay_event(replay_capture::kHostEvent, "pin_pref",
                   key >= 0 ? static_cast<std::size_t>(key) / p.max_experts : 0,
                   key >= 0 ? key % static_cast<std::int32_t>(p.max_experts) : -1,
                   ls, slot, 1);
}

void HostExpertCache::unpin_pref(std::int32_t slot) noexcept {
    if (slot < 0) { return; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return; }
    auto& p = *pools_[pi];
    std::lock_guard lk(p.mu);
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size()) { return; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    if (sl.pref_pins > 0) { --sl.pref_pins; }
    const std::int32_t key = sl.key;
    p.replay_event(replay_capture::kHostEvent, "unpin_pref",
                   key >= 0 ? static_cast<std::size_t>(key) / p.max_experts : 0,
                   key >= 0 ? key % static_cast<std::int32_t>(p.max_experts) : -1,
                   ls, slot, 0);
}

std::int32_t HostExpertCache::lookup(std::size_t layer, std::int32_t expert,
                                     bool count_stats) noexcept {
    if (layer >= layer_pool_.size() || expert < 0) { return -1; }
    const std::size_t pi = layer_pool_[layer];
    auto& p = *pools_[pi];
    std::lock_guard lk(p.mu);
    if (p.slots.empty() || static_cast<std::size_t>(expert) >= p.max_experts) { return -1; }
    const std::int32_t key = p.make_key(layer, expert);
    const std::int32_t ls  = p.index[static_cast<std::size_t>(key)];
    if (ls < 0) {
        if (count_stats) { ++p.misses; }
        p.replay_event(replay_capture::kHostEvent, "lookup_miss", layer, expert, -1, -1,
                       count_stats ? 1 : 0);
        return -1;
    }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    if (!sl.valid || sl.staging) {
        if (count_stats) { ++p.misses; }
        p.replay_event(replay_capture::kHostEvent, "lookup_miss", layer, expert, ls, -1,
                       count_stats ? 1 : 0);
        return -1;
    }
    sl.epoch = p.cur_epoch;
    sl.last_hit = p.pass_clock;
    if (sl.freq < kMaxFreq) { ++sl.freq; }
    if (p.slru_policy && (sl.queue == kQueueSmall || sl.queue == kQueueMain)) {
        p.q_unlink(ls);
        p.q_push_tail(kQueueMain, ls);
        p.slru_cap_protected();
    }
    if (count_stats) { ++p.hits; }
    p.replay_event(replay_capture::kHostEvent, "lookup_hit", layer, expert, ls,
                   encode_handle(pi, ls), count_stats ? 1 : 0);
    return encode_handle(pi, ls);
}

const std::byte* HostExpertCache::blob_data(std::int32_t slot,
                                            std::size_t blob_idx) const noexcept {
    if (slot < 0) { return nullptr; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return nullptr; }
    const auto& p = *pools_[pi];
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size() || blob_idx >= p.blob_count) {
        return nullptr;
    }
    const auto& sl = p.slots[static_cast<std::size_t>(ls)];
    return sl.base + p.blob_off[blob_idx] + sl.prefix[blob_idx];
}

std::uint8_t* HostExpertCache::stage_buf(std::int32_t slot, std::size_t blob_idx) noexcept {
    if (slot < 0) { return nullptr; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return nullptr; }
    auto& p = *pools_[pi];
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size() || blob_idx >= p.blob_count) {
        return nullptr;
    }
    return reinterpret_cast<std::uint8_t*>(p.slots[static_cast<std::size_t>(ls)].base +
                                           p.blob_off[blob_idx]);
}

std::int32_t HostExpertCache::stage_begin(std::size_t layer, std::int32_t expert,
                                          std::span<const std::uint32_t> prefixes,
                                          bool bypass_gate) {
    if (layer >= layer_pool_.size() || expert < 0) { return -1; }
    const std::size_t pi = layer_pool_[layer];
    auto& p = *pools_[pi];
    std::lock_guard lk(p.mu);
    if (p.slots.empty() || static_cast<std::size_t>(expert) >= p.max_experts ||
        prefixes.size() != p.blob_count) {
        return -1;
    }
    const std::int32_t key = p.make_key(layer, expert);
    if (p.index[static_cast<std::size_t>(key)] >= 0) {
        p.replay_event(replay_capture::kHostEvent, "stage_begin_duplicate", layer, expert,
                       p.index[static_cast<std::size_t>(key)], -1, bypass_gate ? 1 : 0);
        return -1;
    }
    const std::int32_t ls = p.score_policy ? p.pick_victim_score(key, bypass_gate)
                            : p.slru_policy ? p.evict_slru()
                                            : p.evict_s3fifo();
    if (ls < 0) {
        p.replay_event(replay_capture::kHostEvent, "stage_begin_reject", layer, expert, -1, -1,
                       bypass_gate ? 1 : 0);
        return -1;
    }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    p.replay_event(replay_capture::kHostEvent, "stage_victim", layer, expert, ls, ls,
                   bypass_gate ? 1 : 0);
    sl.key = key;
    sl.epoch = p.cur_epoch;
    sl.last_hit = p.pass_clock;
    sl.freq = 0;
    sl.valid = false;
    sl.staging = true;
    for (std::size_t b = 0; b < p.blob_count; ++b) { sl.prefix[b] = prefixes[b]; }
    p.replay_event(replay_capture::kHostEvent, "stage_begin", layer, expert, ls,
                   encode_handle(pi, ls), bypass_gate ? 1 : 0);
    return encode_handle(pi, ls);
}

void HostExpertCache::stage_commit(std::int32_t slot, bool force_main) noexcept {
    if (slot < 0) { return; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return; }
    auto& p = *pools_[pi];
    std::lock_guard lk(p.mu);
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size()) { return; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    if (!sl.staging) {
        p.replay_event(replay_capture::kHostEvent, "stage_commit_not_staging", 0, -1, ls, slot,
                       force_main ? 1 : 0);
        return;
    }
    if (sl.key >= 0 && p.index[static_cast<std::size_t>(sl.key)] >= 0) {
        sl.staging = false;
        sl.valid = false;
        sl.key = -1;
        p.q_push_tail(kQueueFree, ls);
        p.replay_event(replay_capture::kHostEvent, "stage_commit_duplicate", 0, -1, ls, slot,
                       force_main ? 1 : 0);
        return;
    }
    sl.staging = false;
    sl.valid = true;
    sl.epoch = p.cur_epoch;
    sl.last_hit = p.pass_clock;
    if (sl.key >= 0) { p.index[static_cast<std::size_t>(sl.key)] = ls; p.present_bits[static_cast<std::size_t>(sl.key)].store(1, std::memory_order_relaxed); }
    if (p.score_policy) {
        sl.freq = 1;
        p.q_push_tail(kQueueMain, ls);
    } else if (p.slru_policy) {
        const bool to_prot = force_main && p.demote_to_main;
        sl.freq = to_prot ? 1 : 0;
        p.q_push_tail(to_prot ? kQueueMain : kQueueSmall, ls);
        if (to_prot) { p.slru_cap_protected(); }
    } else {
        const bool to_main = force_main && p.demote_to_main;
        const bool in_ghost = !to_main && p.ghost_take(sl.key);
        if (in_ghost) { ++p.ghost_hits; }
        sl.freq = (to_main || in_ghost) ? 1 : 0;
        p.q_push_tail((to_main || in_ghost) ? kQueueMain : kQueueSmall, ls);
    }
    ++p.inserts;
    const std::int32_t key = sl.key;
    p.replay_event(replay_capture::kHostEvent, "stage_commit",
                   key >= 0 ? static_cast<std::size_t>(key) / p.max_experts : 0,
                   key >= 0 ? key % static_cast<std::int32_t>(p.max_experts) : -1,
                   ls, slot, force_main ? 1 : 0);
}

void HostExpertCache::stage_abort(std::int32_t slot) noexcept {
    if (slot < 0) { return; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return; }
    auto& p = *pools_[pi];
    std::lock_guard lk(p.mu);
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size()) { return; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    if (!sl.staging) { return; }
    const std::int32_t key = sl.key;
    sl.staging = false;
    sl.valid = false;
    sl.key = -1;
    p.q_push_tail(kQueueFree, ls);
    p.replay_event(replay_capture::kHostEvent, "stage_abort",
                   key >= 0 ? static_cast<std::size_t>(key) / p.max_experts : 0,
                   key >= 0 ? key % static_cast<std::int32_t>(p.max_experts) : -1, ls, slot);
}

void HostExpertCache::release_to_vram(std::size_t layer, std::int32_t expert) noexcept {
    if (layer >= layer_pool_.size() || expert < 0) { return; }
    auto& p = *pools_[layer_pool_[layer]];
    std::lock_guard lk(p.mu);
    if (p.slots.empty() || static_cast<std::size_t>(expert) >= p.max_experts) { return; }
    const std::int32_t key = p.make_key(layer, expert);
    const std::int32_t ls  = p.index[static_cast<std::size_t>(key)];
    if (ls < 0) { return; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    if (!sl.valid || sl.staging) { return; }
    if (!sl.round_pin && sl.pref_pins == 0) {
        p.q_unlink(ls);
        p.index[static_cast<std::size_t>(key)] = -1;
        p.present_bits[static_cast<std::size_t>(key)].store(0, std::memory_order_relaxed);
        sl.valid = false;
        sl.key   = -1;
        sl.freq  = 0;
        p.q_push_tail(kQueueFree, ls);
        ++p.vram_releases;
    } else {
        sl.freq = 0;
        if (!p.score_policy && (sl.queue != kQueueSmall || p.head[kQueueSmall] != ls)) {
            p.q_unlink(ls);
            p.q_push_head(kQueueSmall, ls);
        }
    }
    p.replay_event(replay_capture::kHostEvent, "release_to_vram", layer, expert, ls,
                   encode_handle(layer_pool_[layer], ls), sl.valid ? 0 : 1);
}

std::int32_t HostExpertCache::stage_commit_pinned(std::int32_t slot, bool force_main) noexcept {
    if (slot < 0) { return -1; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return -1; }
    auto& p = *pools_[pi];
    std::lock_guard lk(p.mu);
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size()) { return -1; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    if (!sl.staging) { return -1; }
    if (sl.key >= 0 && p.index[static_cast<std::size_t>(sl.key)] >= 0) {
        const std::int32_t existing = p.index[static_cast<std::size_t>(sl.key)];
        sl.staging = false;
        sl.valid = false;
        sl.key = -1;
        p.q_push_tail(kQueueFree, ls);
        ++p.slots[static_cast<std::size_t>(existing)].pref_pins;
        p.replay_event(replay_capture::kHostEvent, "stage_commit_pinned_duplicate", 0, -1,
                       existing, encode_handle(pi, existing), force_main ? 1 : 0);
        return encode_handle(pi, existing);
    }
    sl.staging = false;
    sl.valid = true;
    sl.epoch = p.cur_epoch;
    sl.last_hit = p.pass_clock;
    ++sl.pref_pins;
    if (sl.key >= 0) {
        p.index[static_cast<std::size_t>(sl.key)] = ls;
        p.present_bits[static_cast<std::size_t>(sl.key)].store(1, std::memory_order_relaxed);
    }
    if (p.score_policy) {
        sl.freq = 1;
        p.q_push_tail(kQueueMain, ls);
    } else if (p.slru_policy) {
        const bool to_prot = force_main && p.demote_to_main;
        sl.freq = to_prot ? 1 : 0;
        p.q_push_tail(to_prot ? kQueueMain : kQueueSmall, ls);
        if (to_prot) { p.slru_cap_protected(); }
    } else {
        const bool to_main = force_main && p.demote_to_main;
        const bool in_ghost = !to_main && p.ghost_take(sl.key);
        if (in_ghost) { ++p.ghost_hits; }
        sl.freq = (to_main || in_ghost) ? 1 : 0;
        p.q_push_tail((to_main || in_ghost) ? kQueueMain : kQueueSmall, ls);
    }
    ++p.inserts;
    const std::int32_t key = sl.key;
    p.replay_event(replay_capture::kHostEvent, "stage_commit_pinned",
                   key >= 0 ? static_cast<std::size_t>(key) / p.max_experts : 0,
                   key >= 0 ? key % static_cast<std::int32_t>(p.max_experts) : -1,
                   ls, slot, force_main ? 1 : 0);
    return slot;
}

void HostExpertCache::touch_hit(std::int32_t slot, bool count_stats) noexcept {
    if (slot < 0) { return; }
    const std::size_t pi = decode_pool(slot);
    const std::int32_t ls = decode_local(slot);
    if (pi >= pools_.size()) { return; }
    auto& p = *pools_[pi];
    std::lock_guard lk(p.mu);
    if (ls < 0 || static_cast<std::size_t>(ls) >= p.slots.size()) { return; }
    auto& sl = p.slots[static_cast<std::size_t>(ls)];
    if (!sl.valid || sl.staging) { return; }
    sl.epoch = p.cur_epoch;
    sl.last_hit = p.pass_clock;
    if (p.slru_policy) {
        p.q_unlink(ls);
        p.q_push_tail(kQueueMain, ls);
        p.slru_cap_protected();
    } else if (!p.score_policy && sl.freq < kMaxFreq) {
        ++sl.freq;
    }
    if (count_stats) { ++p.hits; }
    const std::int32_t key = sl.key;
    p.replay_event(replay_capture::kHostEvent, "touch_hit",
                   key >= 0 ? static_cast<std::size_t>(key) / p.max_experts : 0,
                   key >= 0 ? key % static_cast<std::int32_t>(p.max_experts) : -1,
                   ls, slot, count_stats ? 1 : 0);
}

void HostExpertCache::set_wide_slru_mode(bool wide_q) noexcept {
    for (auto& p : pools_) {
        std::lock_guard lk(p->mu);
        if (!p->slru_policy) { continue; }
        const std::size_t want = wide_q ? p->prot_target_wide : p->prot_target_narrow;
        if (p->prot_target != want) {
            p->prot_target = want;
            p->slru_cap_protected();
        }
        p->replay_event(replay_capture::kHostEvent, "set_wide_slru_mode", 0, -1, -1, -2, wide_q ? 1 : 0);
    }
}

std::vector<std::pair<void*, std::size_t>> HostExpertCache::registered_regions() const {
    std::vector<std::pair<void*, std::size_t>> out;
    for (const auto& p : pools_) {
        out.reserve(out.size() + p->chunks.size());
        for (const auto& ch : p->chunks) {
            if (ch.base && ch.bytes > 0) {
                out.emplace_back(static_cast<void*>(ch.base), ch.bytes);
            }
        }
    }
    return out;
}

void HostExpertCache::clear() noexcept {
    for (auto& p : pools_) { std::lock_guard lk(p->mu); p->clear(); }
}

void HostExpertCache::replay_snapshot() const {
    for (std::size_t pi = 0; pi < pools_.size(); ++pi) {
        auto& p = *pools_[pi];
        std::lock_guard lk(p.mu);
        p.replay_event(replay_capture::kHostSnapshot, "pool", 0, -1);
        for (std::size_t ls = 0; ls < p.slots.size(); ++ls) {
            const std::int32_t key = p.slots[ls].key;
            const std::size_t layer = key >= 0 ? static_cast<std::size_t>(key) / p.max_experts : 0;
            const std::int32_t expert = key >= 0 ? key % static_cast<std::int32_t>(p.max_experts) : -1;
            p.replay_event(replay_capture::kHostSnapshot, "slot", layer, expert,
                           static_cast<std::int32_t>(ls), encode_handle(pi, static_cast<std::int32_t>(ls)));
        }
    }
}

HostExpertCacheStats HostExpertCache::stats() const noexcept {
    HostExpertCacheStats out{};
    out.pinned_bytes = pinned_bytes_;
    out.using_thp = using_thp_;
    out.policy_name = score_policy_ ? "score"
                      : (!pools_.empty() && pools_[0]->slru_policy) ? "slru"
                                                                      : "s3fifo";
    for (const auto& p : pools_) {
        out.hits += p->hits;
        out.misses += p->misses;
        out.inserts += p->inserts;
        out.evictions += p->evictions;
        out.ghost_hits += p->ghost_hits;
        out.rejected_inserts += p->rejected_inserts;
        out.vram_releases += p->vram_releases;
        out.slots_total += p->slots.size();
        out.slots_used += p->qcount[kQueueSmall] + p->qcount[kQueueMain];
    }
    return out;
}

} // namespace ninfer
