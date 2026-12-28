#pragma once

// Layer-ahead expert prefetch and span-layout validation for Raon-1's layer-major prompt spans
// (Executor::Impl::run_prompt_span).
//
// What this does
//   A span streams the ~121 experts of every MoE layer that are not in the persistent VRAM cache
//   through a 4-slot ring, but only AFTER the layer's routing is known, so the PCIe link idles
//   while Pass A (attention + router) runs.  Pass A of the layer is compute-only; on a 2060 at
//   6.2 GB/s the link could land ~20-40 experts in that time.  The Prefetcher copies the first
//   non-resident experts (ascending expert id, the order Pass B consumes them) into idle bank
//   space while Pass A computes; Pass B then consumes the landed slots first and the ring carries
//   on with the rest.  The compute order (shared expert, resident experts ascending, missing
//   experts ascending) is unchanged, so every accumulation into d_moe_y happens in the same
//   order as before and the result is bit-identical.
//
// Measured constraints that shape the design (wp8 notes, ce_arb / ce_sizes2 on the G7):
//   * every H2D copy, whatever its size or stream, is served by ONE copy engine in submission order
//     (a 6 KB upload queued behind 64 experts waits ~78 ms); D2D, D2H, memset and kernels bypass it.
//     So the speculative copies are released in small batches gated on compute progress, never as
//     a whole backlog, and the per-chunk token/position/alpha uploads are done once per span and
//     fed to the chunks by D2D copies (executor.cpp).
//
// Donors (reuse-first inventory; dispositions in the commit message and wp8.md)
//   * KurrynDev13/Basalt-Ada@9cee10da1 src/models/glm5next/prompt_moe.cpp (MIT, (c) 2026 Jesus
//     Gulfo): PromptMoe::ring_start / routed_ring -- the next routed layer's experts are copied in
//     ascending expert order on a copy stream behind per-slot "copied" events that the compute
//     stream waits on, while a "done" event guards slot reuse.  Adapted: a pool of N slots in the
//     borrowed bank instead of a 2 x whole-layer ring (does not fit 6 GiB), per-expert copied
//     events, copies released in compute-gated batches, slot reuse guarded by the host sync that
//     already ends every Pass B.
//   * iamwavecut/ninfer-all (in tree) src/core/expert_delivery.cu fill_ahead / leave_ahead /
//     kAheadRing (Apache-2.0): batched ahead fills on a stream of their own with a landed event per
//     batch.  Inactive on this box (needs two banks); the batching idea is reused here.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::raon1::span {

// ---------------------------------------------------------------------------------------------
// Tuning knobs (environment, read once)
// ---------------------------------------------------------------------------------------------
struct Tuning {
    bool prefetch                 = true;  // NINFER_RAON_SPAN_PREFETCH
    bool h_resident               = true;  // NINFER_RAON_SPAN_H_RESIDENT
    std::uint32_t h_resident_max  = 8192;  // NINFER_RAON_SPAN_H_RESIDENT_MAX  (tokens)
    std::uint32_t pf_max_s        = 16384; // NINFER_RAON_SPAN_PF_MAX_S        spans longer than this run the legacy path
    int batch_resident            = 8;     // NINFER_RAON_SPAN_PF_BATCH        experts per chunk, h resident
    int batch_stream              = 3;     // NINFER_RAON_SPAN_PF_BATCH_STREAM experts per chunk, h streamed
    int batch_mla                 = 3;     // NINFER_RAON_SPAN_PF_BATCH_MLA    experts per MLA visit
    int max_slots                 = 0;     // NINFER_RAON_SPAN_PF_SLOTS        0 = every free slot
    int min_slots                 = 4;     // NINFER_RAON_SPAN_PF_MIN_SLOTS    below this the span stays on the legacy path
    bool stats                    = false; // NINFER_RAON_SPAN_STATS
};

inline long env_long(const char* name, long fallback) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') { return fallback; }
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    return end != v ? x : fallback;
}

inline Tuning read_tuning() {
    Tuning t;
    t.prefetch       = env_long("NINFER_RAON_SPAN_PREFETCH", 1) != 0;
    t.h_resident     = env_long("NINFER_RAON_SPAN_H_RESIDENT", 1) != 0;
    t.h_resident_max = std::uint32_t(std::max<long>(0, env_long("NINFER_RAON_SPAN_H_RESIDENT_MAX", 8192)));
    t.pf_max_s       = std::uint32_t(std::max<long>(0, env_long("NINFER_RAON_SPAN_PF_MAX_S", 16384)));
    t.batch_resident = int(std::max<long>(1, env_long("NINFER_RAON_SPAN_PF_BATCH", 8)));
    t.batch_stream   = int(std::max<long>(1, env_long("NINFER_RAON_SPAN_PF_BATCH_STREAM", 3)));
    t.batch_mla      = int(std::max<long>(1, env_long("NINFER_RAON_SPAN_PF_BATCH_MLA", 3)));
    t.max_slots      = int(std::max<long>(0, env_long("NINFER_RAON_SPAN_PF_SLOTS", 0)));
    t.min_slots      = int(std::max<long>(1, env_long("NINFER_RAON_SPAN_PF_MIN_SLOTS", 4)));
    t.stats          = env_long("NINFER_RAON_SPAN_STATS", 0) != 0;
    return t;
}

inline const Tuning& tuning() {
    static const Tuning t = read_tuning();
    return t;
}

// ---------------------------------------------------------------------------------------------
// Bank layout validation
// ---------------------------------------------------------------------------------------------
// The borrowed bank is carved into regions that live in different phases of the span.  Two regions
// may share bytes only when no phase has both live.  The executor registers every region group it
// carves and refuses (falls back to the legacy layout) when this reports a clash, so an
// arithmetic slip cannot turn into silent memory corruption.
enum Phase : std::uint32_t {
    kPhaseRdaA  = 1, // Pass A of an RDA layer (and layer 0)
    kPhaseMlaA  = 2, // Pass A of an MLA layer
    kPhaseB     = 4, // Pass B (MoE) of any layer
    kPhaseFinal = 8, // the final-layer KV pass
    kPhaseAll   = 15,
};

struct Region {
    const char* name   = "";
    std::size_t begin  = 0;
    std::size_t end    = 0;
    std::uint32_t live = 0;
};

// Empty string when the layout is sound, otherwise what is wrong.
inline std::string check_regions(std::span<const Region> regions, std::size_t bank_bytes) {
    for (const auto& r : regions) {
        if (r.begin > r.end) { return std::string("region ") + r.name + " is inverted"; }
        if (r.end > bank_bytes) {
            return std::string("region ") + r.name + " ends at " + std::to_string(r.end) +
                   " past the bank (" + std::to_string(bank_bytes) + ")";
        }
    }
    for (std::size_t i = 0; i < regions.size(); ++i) {
        for (std::size_t j = i + 1; j < regions.size(); ++j) {
            const auto& a = regions[i];
            const auto& b = regions[j];
            if (a.begin == a.end || b.begin == b.end) { continue; }
            if ((a.live & b.live) == 0) { continue; }
            if (a.begin < b.end && b.begin < a.end) {
                return std::string("regions ") + a.name + " and " + b.name +
                       " overlap while both live";
            }
        }
    }
    return {};
}

// ---------------------------------------------------------------------------------------------
// Pure host planning helpers (unit tested)
// ---------------------------------------------------------------------------------------------
// The first `cap` experts that are not resident, ascending.  `resident(e)` says whether expert e
// is in the persistent VRAM cache.  Ascending order is what makes the prefetched set a PREFIX of
// the layer's miss list (the experts Pass B must stream), which keeps the compute order intact.
template <class ResidentFn>
inline std::vector<int> select_candidates(int experts, int cap, ResidentFn&& resident) {
    std::vector<int> out;
    if (cap <= 0) { return out; }
    out.reserve(std::size_t(std::min(experts, cap)));
    for (int e = 0; e < experts && int(out.size()) < cap; ++e) {
        if (!resident(e)) { out.push_back(e); }
    }
    return out;
}

struct ExpertSrc {
    const void* gu       = nullptr;
    std::size_t gu_bytes = 0;
    const void* dn       = nullptr;
    std::size_t dn_bytes = 0;
};

struct PoolGeometry {
    std::uint8_t* base = nullptr; // 256-byte aligned
    std::size_t gu_pad = 0;       // slot's gate_up part (blob + zeroed read-past tail)
    std::size_t dn_pad = 0;       // slot's down part
    int slots          = 0;
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return gu_pad + dn_pad; }
    [[nodiscard]] void* gu(int j) const noexcept { return base + std::size_t(j) * slot_bytes(); }
    [[nodiscard]] void* dn(int j) const noexcept {
        return base + std::size_t(j) * slot_bytes() + gu_pad;
    }
};

// ---------------------------------------------------------------------------------------------
// The prefetcher
// ---------------------------------------------------------------------------------------------
class Prefetcher {
public:
    static constexpr int kMaxSlots = 192;

    struct Stats {
        std::uint64_t layers = 0, issued = 0, used = 0, pumps = 0;
    };

    Prefetcher() = default;
    Prefetcher(const Prefetcher&)            = delete;
    Prefetcher& operator=(const Prefetcher&) = delete;
    ~Prefetcher() { destroy(); }

    // Once, from the executor constructor: the compute stream, and the copy stream the prefetch
    // owns (non-blocking, used for nothing else).
    void create(cudaStream_t compute, cudaStream_t copy) {
        compute_ = compute;
        copy_    = copy;
        for (auto& ev : copied_) { check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "event"); }
        check(cudaEventCreateWithFlags(&gate_, cudaEventDisableTiming), "gate event");
        check(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming), "done event");
        created_ = true;
    }

    // Per span: the idle bank space and the number of expert ids.
    void configure(const PoolGeometry& pool, int experts, int slot_cap) {
        pool_   = pool;
        slots_  = std::min({pool.slots, kMaxSlots, slot_cap > 0 ? slot_cap : kMaxSlots});
        if (slots_ < 0) { slots_ = 0; }
        slot_of_.assign(std::size_t(experts), -1);
        layer_ = -1;
        issued_ = target_ = 0;
        cand_.clear();
        stats_ = {};
    }
    [[nodiscard]] int slots() const noexcept { return slots_; }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }

    // Starts a layer: `cand` are the experts to prefetch for it, in the order Pass B will consume
    // them (see select_candidates), and `src(e)` names the pinned host blobs of expert e.
    void begin_layer(int layer, std::vector<int> cand, std::function<ExpertSrc(int)> src) {
        if (layer_ >= 0) { end_layer(); }
        if (int(cand.size()) > slots_) { cand.resize(std::size_t(slots_)); }
        layer_  = layer;
        cand_   = std::move(cand);
        src_    = std::move(src);
        target_ = int(cand_.size());
        issued_ = 0;
    }
    [[nodiscard]] int layer() const noexcept { return layer_; }
    [[nodiscard]] int issued() const noexcept { return issued_; }

    // Releases up to `budget` more copies, gated on the compute stream's progress so far: the
    // copies start only once the compute work enqueued before this call has finished.  Called once
    // per chunk of Pass A, this keeps the copy engine's FIFO shallow (the h-chunk, grp upload
    // and token uploads that follow never queue behind more than one batch).
    void pump(int budget) {
        if (layer_ < 0 || issued_ >= target_ || budget <= 0) { return; }
        check(cudaEventRecord(gate_, compute_), "gate record");
        check(cudaStreamWaitEvent(copy_, gate_, 0), "gate wait");
        for (int n = 0; n < budget && issued_ < target_; ++n, ++issued_) {
            const int j       = issued_;
            const int e       = cand_[std::size_t(j)];
            const ExpertSrc s = src_(e);
            check(cudaMemcpyAsync(pool_.gu(j), s.gu, s.gu_bytes, cudaMemcpyHostToDevice, copy_),
                  "prefetch gate_up copy");
            check(cudaMemcpyAsync(pool_.dn(j), s.dn, s.dn_bytes, cudaMemcpyHostToDevice, copy_),
                  "prefetch down copy");
            check(cudaEventRecord(copied_[j], copy_), "prefetch copied record");
            slot_of_[std::size_t(e)] = j;
        }
        ++stats_.pumps;
    }

    // Pass B: how many leading entries of the ascending miss list were prefetched.
    [[nodiscard]] int leading(std::span<const int> misses) const {
        int k = 0;
        while (k < int(misses.size()) && slot_of_[std::size_t(misses[std::size_t(k)])] >= 0) { ++k; }
        return k;
    }
    [[nodiscard]] int slot_of(int e) const { return slot_of_[std::size_t(e)]; }
    [[nodiscard]] void* gu(int slot) const noexcept { return pool_.gu(slot); }
    [[nodiscard]] void* dn(int slot) const noexcept { return pool_.dn(slot); }

    // The compute stream may read `slot` after this.
    void wait_ready(int slot) {
        check(cudaStreamWaitEvent(compute_, copied_[slot], 0), "prefetch ready wait");
    }

    void note_used(int n) { stats_.used += std::uint64_t(n); }

    // After the layer's Pass B work is enqueued: every copy of this layer (consumed or not) has
    // landed before any later compute-stream work, so the next layer's Pass A may overlay the
    // bank and the slots may be refilled.  The host sync that ends Pass B then covers the copies.
    void end_layer() {
        if (layer_ < 0) { return; }
        if (issued_ > 0) {
            check(cudaEventRecord(done_, copy_), "done record");
            check(cudaStreamWaitEvent(compute_, done_, 0), "done wait");
            for (int j = 0; j < issued_; ++j) { slot_of_[std::size_t(cand_[std::size_t(j)])] = -1; }
        }
        ++stats_.layers;
        stats_.issued += std::uint64_t(issued_);
        layer_  = -1;
        issued_ = target_ = 0;
        cand_.clear();
    }

    // Host-side wait for every copy this prefetcher enqueued (end of span, error paths).
    void drain() noexcept {
        if (copy_ != nullptr) { cudaStreamSynchronize(copy_); }
    }

private:
    static void check(cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("raon1 span prefetch: ") + what + ": " +
                                     cudaGetErrorString(err));
        }
    }
    void destroy() noexcept {
        if (!created_) { return; }
        for (auto& ev : copied_) {
            if (ev) { cudaEventDestroy(ev); ev = nullptr; }
        }
        if (gate_) { cudaEventDestroy(gate_); gate_ = nullptr; }
        if (done_) { cudaEventDestroy(done_); done_ = nullptr; }
        created_ = false;
    }

    cudaStream_t compute_ = nullptr;
    cudaStream_t copy_    = nullptr;
    cudaEvent_t copied_[kMaxSlots]{};
    cudaEvent_t gate_ = nullptr;
    cudaEvent_t done_ = nullptr;
    bool created_     = false;

    PoolGeometry pool_{};
    int slots_ = 0;
    std::vector<int> slot_of_; // expert -> slot, -1 when not prefetched for the current layer
    std::vector<int> cand_;
    std::function<ExpertSrc(int)> src_;
    int layer_  = -1;
    int issued_ = 0;
    int target_ = 0;
    Stats stats_{};
};

} // namespace ninfer::models::raon1::span
