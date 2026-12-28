#include "models/muse_glimmer/host_rows.h"
#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/ffn_codec.h"

#include "core/device_wait.h"
#include "core/graph_branch.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/stq/orbit_linear.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::models::muse_glimmer {
namespace {

constexpr int kHeader = 16;

std::int64_t row_bytes(const Weight& w) {
    if (is_stq(w.qtype)) { return stq_row_bytes(w.qtype, w.k); }
    const auto block = gguf_block_shape(w.qtype);
    return std::int64_t(w.k / block.elements) * block.bytes;
}

} // namespace

bool HostRows::takes(const Weight& w) noexcept {
    if (is_stq(w.qtype)) {
        return w.qdata != nullptr && w.scales != nullptr && w.input_columns == nullptr &&
               w.output_rows == nullptr && w.multiplier == 1.0F &&
               ops::stq_cpu_supported(w.qtype, w.k, w.rpbh);
    }
    return is_gguf(w.qtype) && w.layout == QuantLayout::GgufBlocks && w.qdata != nullptr &&
           w.input_columns == nullptr && w.output_rows == nullptr && w.multiplier == 1.0F &&
           ops::gguf_cpu_supported(w.qtype) && w.k % 256 == 0;
}

HostRows::HostRows(const RankContext& rank, HostRowsOptions options, int max_k, int max_rows)
    : options_(options), device_(rank.device), max_k_(max_k), max_rows_(max_rows) {
    if (options_.threads == 0 || options_.max_tokens <= 0 || max_k <= 0 || max_rows <= 0) {
        throw std::invalid_argument("host rows: invalid options");
    }
    backend_     = ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic);
    sequence_    = DeviceBuffer(sizeof(std::uint32_t));
    sequence_.fill(0);
    input_bytes_ = std::max(ops::gguf::vector_activation_bytes(max_k, options_.max_tokens),
                            std::size_t(max_k) * std::size_t(options_.max_tokens) * 2);
    activation_  = DeviceBuffer(input_bytes_);
    input_       = std::make_unique<PinnedHostBuffer>(input_bytes_);
    output_      = std::make_unique<PinnedHostBuffer>(std::size_t(max_rows) *
                                                      std::size_t(options_.max_tokens) * 4);
    handshake_   = std::make_unique<CudaHostHandshake>(
        rank, static_cast<std::uint32_t*>(sequence_.p), "muse host rows");
    pool_   = std::make_unique<CpuSpinPool>(options_.threads, true);
    const char* tiled = std::getenv("NINFER_HOST_ROWS_TILED");
    tiled_ = ops::q4k_tiled_available() && !(tiled != nullptr && tiled[0] == '0');
    // The execution layout of the host matrices (gguf_cpu_q4k_tiled.h). The default is the
    // byte-exact 134-byte split view; NINFER_HOST_ROWS_LAYOUT names another.
    if (const char* name = std::getenv("NINFER_HOST_ROWS_LAYOUT")) {
        const std::string want(name);
        if (want == "interleaved144") { layout_ = ops::Q4KTiledLayout::Interleaved144; }
        else if (want == "split144") { layout_ = ops::Q4KTiledLayout::Split144; }
        else if (want == "split136") { layout_ = ops::Q4KTiledLayout::Split136; }
        else if (want == "split134") { layout_ = ops::Q4KTiledLayout::Split134; }
        else if (want == "split132") { layout_ = ops::Q4KTiledLayout::Split132; }
        else { throw std::invalid_argument("NINFER_HOST_ROWS_LAYOUT: " + want); }
    }
    if (const char* share = std::getenv("NINFER_HOST_GPU_SHARE")) { gpu_share_ = std::atof(share); }
    if (const char* spin = std::getenv("NINFER_HOST_ROWS_SPIN_US")) { spin_us_ = std::atoi(spin); }
    if (std::getenv("NINFER_HOST_ROWS_DEVICE_STATS") != nullptr) {
        device_stats_ = true;
        device_counters_ = DeviceBuffer(std::size_t(kDeviceStatJobs) * 5 * sizeof(unsigned long long));
        device_counters_.fill(0);
    }
    worker_ = std::thread([this] { run(); });
}

HostRows::~HostRows() {
    stopping_.store(true, std::memory_order_release);
    if (worker_.joinable()) { worker_.join(); }
    if (std::getenv("NINFER_HOST_ROWS_STATS") != nullptr) {
        std::fprintf(stderr,
                     "host rows layout: %.2f MiB repacked for %.2f MiB stored (%.2f%%), %llu "
                     "non-uniform blocks, %llu matrices on the 144-byte layout\n",
                     double(repacked_bytes_) / 1048576.0, double(stored_bytes_) / 1048576.0,
                     stored_bytes_ == 0 ? 0.0 : 100.0 * double(repacked_bytes_) / double(stored_bytes_),
                     static_cast<unsigned long long>(nonuniform_blocks_),
                     static_cast<unsigned long long>(fallback_matrices_));
        const HostRowsStats s = stats();
        std::fprintf(stderr,
                     "host rows: %llu calls, %llu columns, %.3f s on the CPU\n"
                     "  CPU path bytes (layout-aware estimate): %.2f GiB (%.1f GB/s over measured CPU time)\n"
                     "  GPU mapped-path bytes (estimate):     %.2f GiB\n"
                     "  GPU resident-path bytes (estimate):   %.2f GiB\n"
                     "  the whole matrix, whoever read it:   %.2f GiB (the M2 counter, not traffic)\n",
                     static_cast<unsigned long long>(s.calls),
                     static_cast<unsigned long long>(s.columns), s.cpu_seconds,
                     double(s.cpu_bytes) / double(1ULL << 30),
                     s.cpu_seconds > 0 ? double(s.cpu_bytes) / s.cpu_seconds / 1e9 : 0.0,
                     double(s.gpu_mapped_bytes) / double(1ULL << 30),
                     double(s.gpu_resident_bytes) / double(1ULL << 30),
                     double(s.logical_bytes) / double(1ULL << 30));
        if (device_stats_) {
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<unsigned long long> values(std::size_t(kDeviceStatJobs) * 5);
            CUDA_CHECK(cudaMemcpy(values.data(), device_counters_.p,
                                  values.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            unsigned long long totals[5] = {};
            for (int tag = 0; tag < kDeviceStatJobs; ++tag) {
                const unsigned long long* at = values.data() + std::size_t(tag) * 5;
                for (int k = 0; k < 5; ++k) { totals[k] += at[k]; }
                if (at[0] == 0) { continue; }
                std::fprintf(stderr,
                             "host rows device tag %d: %llu calls, %llu columns, mapped %.2f GiB, "
                             "resident %.2f GiB, logical %.2f GiB (includes graph replays)\n",
                             tag, at[0], at[1], double(at[2]) / double(1ULL << 30),
                             double(at[3]) / double(1ULL << 30), double(at[4]) / double(1ULL << 30));
            }
            std::fprintf(stderr,
                         "host rows device totals: %llu calls, %llu columns, mapped %.2f GiB, "
                         "resident %.2f GiB, logical %.2f GiB (includes graph replays)\n",
                         totals[0], totals[1], double(totals[2]) / double(1ULL << 30),
                         double(totals[3]) / double(1ULL << 30), double(totals[4]) / double(1ULL << 30));
        }
        if (std::getenv("NINFER_HOST_ROWS_WIDTH_STATS") != nullptr) {
            for (int t = 1; t <= kWidthStats; ++t) {
                const auto calls = width_calls_[std::size_t(t)].load();
                if (calls == 0) { continue; }
                std::fprintf(stderr,
                             "host rows width %d: %llu calls, %.3f CPU s, CPU %.2f GiB, mapped "
                             "%.2f GiB, resident %.2f GiB, logical %.2f GiB\n",
                             t, static_cast<unsigned long long>(calls),
                             double(width_cpu_ns_[std::size_t(t)].load()) * 1e-9,
                             double(width_cpu_bytes_[std::size_t(t)].load()) / double(1ULL << 30),
                             double(width_mapped_bytes_[std::size_t(t)].load()) / double(1ULL << 30),
                             double(width_resident_bytes_[std::size_t(t)].load()) / double(1ULL << 30),
                             double(width_logical_bytes_[std::size_t(t)].load()) / double(1ULL << 30));
            }
        }
    }
}

ops::Q4KTiledMatrix HostRows::repack(const ops::GgufCpuMatrix& part) {
    const std::size_t blocks = std::size_t(part.rows) * std::size_t(part.k / 256);
    stored_bytes_ += blocks * 144;
    // How many blocks of this matrix are not uniform: the compact layouts need every block's eight
    // scales and eight minimums to agree. One pass, counted here so the log can publish it.
    std::uint64_t nonuniform = 0;
    std::vector<std::uint32_t> table;
    std::size_t entries = 0;
    ops::Q4KTiledLayout layout = layout_;
    if (ops::q4k_tiled_layout_info(layout).needs_uniform) {
        table.assign(65536, 0);
        entries = ops::q4k_tiled_tuple_table(part.data, blocks, table.data(), table.size(),
                                             &nonuniform);
        if (nonuniform != 0 || entries > table.size()) {
            std::fprintf(stderr,
                         "host rows: a %d x %d matrix has %llu non-uniform blocks or %zu tuples: "
                         "the 144-byte layout\n",
                         part.rows, part.k, static_cast<unsigned long long>(nonuniform), entries);
            layout = ops::Q4KTiledLayout::Interleaved144;
            ++fallback_matrices_;
            table.clear();
            entries = 0;
        }
    }
    nonuniform_blocks_ += nonuniform;
    const auto info       = ops::q4k_tiled_layout_info(layout);
    const std::size_t code_bytes = blocks * std::size_t(info.code_stride);
    const std::size_t meta_bytes =
        layout == ops::Q4KTiledLayout::Interleaved144 ? 0 : blocks * std::size_t(info.meta_stride);
    repacked_.push_back(std::make_unique<PinnedHostBuffer>(code_bytes + meta_bytes + 64));
    auto* base  = static_cast<std::uint8_t*>(repacked_.back()->data());
    auto* codes = base + ((64 - (reinterpret_cast<std::uintptr_t>(base) & 63)) & 63);
    auto* meta  = layout == ops::Q4KTiledLayout::Interleaved144 ? nullptr : codes + code_bytes;
    // Repack whole panels on the pool: a layer's matrices are hundreds of MiB.
    const int panel_blocks = part.rows % ops::Q4KTiledMatrix::panel == 0 &&
                             (layout == ops::Q4KTiledLayout::Split134 ||
                              layout == ops::Q4KTiledLayout::Split136) ? part.k / 256 : 0;
    const auto step = std::size_t(panel_blocks ? panel_blocks * ops::Q4KTiledMatrix::panel : 1);
    const std::size_t pieces = std::size_t(pool_->threads()) * 4;
    std::atomic<bool> fits{true};
    pool_->run(
        pieces,
        [&](std::size_t i) {
            const std::size_t a = blocks / step * i / pieces * step;
            const std::size_t b = blocks / step * (i + 1) / pieces * step;
            const auto r = ops::q4k_tiled_repack_range(
                part.data + a * 144, codes + a * std::size_t(info.code_stride),
                meta != nullptr ? meta + a * std::size_t(info.meta_stride) : nullptr,
                table.empty() ? nullptr : table.data(), entries, b - a, layout, panel_blocks);
            if (!r.fits) { fits.store(false, std::memory_order_relaxed); }
        },
        [] {}, false);
    if (!fits.load()) { throw std::runtime_error("host rows: a compact repack did not fit"); }
    repacked_bytes_ += code_bytes + meta_bytes + entries * 4;
    ops::Q4KTiledMatrix w;
    w.codes       = layout == ops::Q4KTiledLayout::Interleaved144 ? codes + kHeader : codes;
    w.meta        = layout == ops::Q4KTiledLayout::Interleaved144 ? codes : meta;
    w.table       = table.empty() ? nullptr : table.data();
    w.rows        = part.rows;
    w.k           = part.k;
    w.blocks      = part.k / 256;
    w.code_stride = info.code_stride;
    w.meta_stride = info.meta_stride;
    w.layout      = layout;
    w.panelled    = panel_blocks != 0;
    // The table must outlive this call: keep it beside the buffer.
    tables_.push_back(std::move(table));
    w.table = tables_.back().empty() ? nullptr : tables_.back().data();
    return w;
}

bool HostRows::uniform_q4k(int tag) const {
    const auto& job = jobs_.at(std::size_t(tag));
    return !job.tiled.empty() && std::all_of(job.tiled.begin(), job.tiled.end(), [](const auto& w) {
        return ops::q4k_tiled_layout_info(w.layout).needs_uniform;
    });
}

void HostRows::rebuild_tasks(Job& job) {
    std::vector<RowPart> row_parts, whole;
    job.offsets.clear();
    job.rows        = 0;
    job.bytes       = 0;
    job.share_bytes = 0;
    job.split       = false;
    for (std::size_t i = 0; i < job.parts.size(); ++i) {
        const auto& part = job.parts[i];
        job.offsets.push_back(job.rows);
        job.rows += part.rows;
        job.bytes += std::uint64_t(part.row_bytes) * std::uint64_t(part.rows);
        job.share_bytes += std::uint64_t(part.row_bytes) * std::uint64_t(job.gpu_rows[i]);
        job.split = job.split || job.gpu_rows[i] > 0;
        row_parts.push_back({part.rows - job.gpu_rows[i], double(part.k)});
        whole.push_back({part.rows, double(part.k)});
    }
    job.cpu_bytes   = 0;
    job.cpu_rows    = 0;
    for (std::size_t i = 0; i < job.parts.size(); ++i) {
        const int rows = job.parts[i].rows - job.gpu_rows[i];
        job.cpu_rows += rows;
        job.cpu_bytes += std::uint64_t(job.cpu_row_bytes[i]) * std::uint64_t(rows);
    }
    const int quantum = job.tiled.empty() ? 32 : 2 * ops::Q4KTiledMatrix::panel;
    job.tasks       = row_tasks(row_parts, pool_->threads(), quantum, options_.per_thread);
    job.whole_tasks = row_tasks(whole, pool_->threads(), quantum, options_.per_thread);
    // The CPU's rows start past the GPU's in each part.
    for (RowTask& task : job.tasks) {
        task.begin += job.gpu_rows[task.part];
        task.end += job.gpu_rows[task.part];
    }
}

void HostRows::set_share(int tag, std::size_t part, int rows) {
    std::lock_guard lock(state_mutex_);
    Job& job = jobs_.at(std::size_t(tag));
    if (part >= job.parts.size()) {
        throw std::invalid_argument("host rows: no such part");
    }
    job.gpu_rows[part] = std::clamp(rows, 0, job.parts[part].rows);
    rebuild_tasks(job);
}

int HostRows::add(std::span<const Weight* const> parts) {
    if (parts.empty()) { throw std::invalid_argument("host rows: a projection needs a matrix"); }
    Job job;
    job.k          = parts.front()->k;
    job.format     = parts.front()->qtype;
    job.is_stq_job = is_stq(job.format);
    bool all_q4k   = !job.is_stq_job;
    int total_rows = 0;
    for (const Weight* w : parts) {
        if (!takes(*w) || w->k != job.k || is_stq(w->qtype) != job.is_stq_job) {
            throw std::invalid_argument("host rows: the parts are not GGUF/STQ matrices of one input "
                                        "with CPU rows");
        }
        if (w->qtype != QType::GGUF_Q4_K) { all_q4k = false; }
        if (std::find(job.unique_formats.begin(), job.unique_formats.end(), w->qtype) ==
            job.unique_formats.end()) {
            job.unique_formats.push_back(w->qtype);
        }
        const std::int64_t rb = row_bytes(*w);
        job.parts.push_back({w->qtype, static_cast<const std::uint8_t*>(w->qdata), rb, w->n, w->k});
        job.mapped.push_back(*w);
        // STQ parts default to 0 mapped PCIe share (GPU takes resident copies only).
        const int g = (!job.is_stq_job && gpu_share_ > 0) ? int(double(w->n) * gpu_share_) / 32 * 32 : 0;
        job.gpu_rows.push_back(std::min(g, w->n));
        job.default_gpu_rows.push_back(job.gpu_rows.back());
        job.resident.push_back(nullptr);
        job.resident_rows.push_back(0);
        job.cpu_row_bytes.push_back(rb);
        if (job.is_stq_job) {
            // Ensure BF16 row norms are host-readable by CPU threads.
            const std::uint16_t* host_norms = static_cast<const std::uint16_t*>(w->scales);
            cudaPointerAttributes attr{};
            if (cudaPointerGetAttributes(&attr, w->scales) == cudaSuccess &&
                attr.type == cudaMemoryTypeDevice) {
                stq_host_norms_.emplace_back(std::size_t(w->n));
                CUDA_CHECK(cudaMemcpy(stq_host_norms_.back().data(), w->scales,
                                      std::size_t(w->n) * sizeof(std::uint16_t),
                                      cudaMemcpyDeviceToHost));
                host_norms = stq_host_norms_.back().data();
            }
            const float factor = ops::detail::orbit_factor(w->qtype, w->k, w->rpbh.code_scale);
            job.stq_parts.push_back({w->qtype, static_cast<const std::uint8_t*>(w->qdata),
                                     host_norms, w->k, factor});
            std::shared_ptr<const ops::StqCpuBasis> basis;
            for (const auto& entry : stq_bases_) {
                if (entry.first.first == w->k && entry.first.second == w->rpbh) {
                    basis = entry.second;
                    break;
                }
            }
            if (!basis) {
                basis = std::make_shared<ops::StqCpuBasis>(w->rpbh, w->k);
                stq_bases_.emplace_back(std::make_pair(w->k, w->rpbh), basis);
                stq_activations_[basis.get()].fit(options_.max_tokens, w->k);
            }
            job.stq_part_bases.push_back(basis);
            if (std::find(job.stq_unique_bases.begin(), job.stq_unique_bases.end(), basis) ==
                job.stq_unique_bases.end()) {
                job.stq_unique_bases.push_back(basis);
            }
        }
        total_rows += w->n;
    }
    if (job.k > max_k_ || total_rows > max_rows_) {
        throw std::invalid_argument("host rows: a projection exceeds the planned buffers");
    }
    rebuild_tasks(job);
    if (tiled_ && all_q4k) {
        for (std::size_t i = 0; i < job.parts.size(); ++i) {
            ops::Q4KTiledMatrix view = repack(job.parts[i]);
            job.cpu_row_bytes[i] = std::int64_t(view.blocks) * ops::q4k_tiled_block_bytes(view.layout);
            job.tiled.push_back(view);
        }
        // The row tasks were derived before the compact row sizes were known.
        rebuild_tasks(job);
        interleaved_[job.k].resize(std::size_t(job.k) * std::size_t(options_.max_tokens));
    }
    if (!job.is_stq_job) {
        for (QType fmt : job.unique_formats) {
            const auto key = std::make_pair(job.k, fmt);
            if (!activations_.contains(key)) {
                activations_.emplace(key, ops::GgufCpuActivation(options_.max_tokens, job.k));
            }
        }
    }
    jobs_.push_back(std::move(job));
    return int(jobs_.size() - 1);
}

void HostRows::pack_ffn(int tag, bool gate_up, bool entropy, bool compact_gates) {
    // Reuse the completed Split134 census and panel metadata. Codes come
    // directly from stored GGUF order, without a CPU tile round trip.
    const auto& job = jobs_.at(std::size_t(tag));
    if (job.tiled.size() != job.parts.size()) { return; }
    for (std::size_t part = 0; part < job.parts.size(); ++part) {
        const auto& view = job.tiled[part];
        if (view.layout != ops::Q4KTiledLayout::Split134) { continue; }
        const std::size_t blocks = std::size_t(view.rows) * view.blocks;
        if (!blocks || blocks % 16 || blocks > 0xffffff) { continue; }
        const auto* src   = part_host(tag, part);
        const auto symbol = [](unsigned v) { return ((v >> 2) & 3) | ((v >> 4) & 12); };
        const auto groups = blocks / 16;
        std::vector<unsigned> start(groups + 1);
        const auto parallel = [&](auto fn) {
            const std::size_t pieces = std::size_t(pool_->threads()) * 4;
            pool_->run(
                pieces,
                [&](std::size_t i) {
                    for (auto g = groups * i / pieces; g < groups * (i + 1) / pieces; ++g) {
                        fn(g);
                    }
                },
                [] {}, false);
        };
        std::size_t bytes = 134 * blocks;
        if (entropy) {
            parallel([&](std::size_t g) {
                unsigned n = 0;
                for (auto i = g * 16; i < g * 16 + 16; ++i) {
                    for (int j = 0; j < 128; ++j) {
                        n += codec::book.length[symbol(src[i * 144 + 16 + j])];
                    }
                }
                start[g + 1] = (n + 31) / 32;
            });
            start[0] = unsigned((70 * blocks + 4 * groups + 4 * blocks) / 4);
            std::partial_sum(start.begin(), start.end(), start.begin());
            bytes = (std::size_t(start.back()) + 1) * 4; // final lookahead word
            if (bytes >= blocks * 144) { continue; }
        }
        bytes = (bytes + 255) & ~std::size_t(255);
        Transport packed{PinnedHostBuffer(bytes), int(blocks), entropy,
                         compact_gates && gate_up && part == 0 && job.parts.size() == 2};
        auto* dst   = static_cast<std::uint8_t*>(packed.data.data());
        auto* codes = dst + 6 * blocks;
        if (entropy) { std::memset(dst + 4 * start.back(), 0, bytes - 4 * start.back()); }
        parallel([&](std::size_t g) {
            for (auto i = g * 16; i < g * 16 + 16; ++i) {
                // Invert q4k_tiled_repack_range's eight-row panel permutation.
                constexpr auto panel = ops::Q4KTiledMatrix::panel;
                const auto row       = i / view.blocks;
                const auto b =
                    view.panelled
                        ? (row / panel * view.blocks + i % view.blocks) * panel + row % panel
                        : i;
                const auto* meta = view.meta + 6 * b;
                std::memcpy(dst + 4 * i, meta, 4);
                std::memcpy(dst + 4 * blocks + 2 * i, meta + 4, 2);
                const auto* qs = src + i * 144 + 16;
                if (!entropy) {
                    std::memcpy(codes + i * 128, qs, 128);
                    continue;
                }
                for (int j = 0; j < 64; ++j) {
                    const auto lo     = [](unsigned v) { return (v & 3) | ((v >> 2) & 12); };
                    codes[i * 64 + j] = std::uint8_t(lo(qs[j * 2]) | (lo(qs[j * 2 + 1]) << 4));
                }
            }
            if (!entropy) { return; }
            auto* index       = reinterpret_cast<unsigned*>(codes + 64 * blocks);
            auto* offsets     = reinterpret_cast<std::uint16_t*>(index + groups);
            index[g]          = start[g];
            auto* out         = reinterpret_cast<unsigned*>(dst) + start[g];
            std::uint64_t acc = 0;
            unsigned n = 0, pos = 0;
            for (unsigned lane = 0; lane < 32; ++lane) {
                offsets[g * 32 + lane] = std::uint16_t(pos);
                for (auto i = g * 16; i < g * 16 + 16; ++i) {
                    const auto* q = src + 144 * i + 16 + 4 * lane;
                    for (int j = 0; j < 4; ++j) {
                        const auto id  = symbol(q[j]);
                        const auto len = codec::book.length[id];
                        acc            = (acc << len) | codec::book.code[id];
                        n += len;
                        pos += len;
                    }
                    if (n >= 32) {
                        n -= 32;
                        *out++ = unsigned(acc >> n);
                    }
                }
            }
            if (n) { *out = unsigned(acc << (32 - n)); }
        });
        transport_.emplace(src, std::move(packed));
    }
}

void HostRows::verify_transport(cudaStream_t stream) const {
    // Exercise the actual device inverse over every encoded byte, independently
    // of which KV pages happen to be lent at this prompt length.
    std::size_t largest = 0, raw = 0, compact = 0;
    for (const auto& [_, v] : transport_) {
        largest = std::max(largest, std::size_t(v.blocks) * 144);
    }
    if (!largest) { throw std::runtime_error("no compact FFN matrices"); }
    DeviceBuffer in(largest), out(largest);
    PinnedHostBuffer check(largest);
    cudaEvent_t e[4];
    for (auto& event : e) { CUDA_CHECK(cudaEventCreate(&event)); }
    float ms[3]{};
    for (const auto& [src, v] : transport_) {
        const auto bytes = std::size_t(v.blocks) * 144;
        CUDA_CHECK(cudaEventRecord(e[0], stream));
        CUDA_CHECK(cudaMemcpyAsync(in.p, src, bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(e[1], stream));
        CUDA_CHECK(
            cudaMemcpyAsync(in.p, v.data.data(), v.data.size(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(e[2], stream));
        kernels::restore_ffn(in.p, out.p, v.blocks, v.entropy, stream);
        CUDA_CHECK(cudaEventRecord(e[3], stream));
        CUDA_CHECK(cudaMemcpyAsync(check.data(), out.p, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        for (int j = 0; j < 3; ++j) {
            float t = 0;
            CUDA_CHECK(cudaEventElapsedTime(&t, e[j], e[j + 1]));
            ms[j] += t;
        }
        if (std::memcmp(src, check.data(), bytes)) {
            throw std::runtime_error("FFN restore mismatch");
        }
        raw += bytes;
        compact += v.data.size();
    }
    for (auto event : e) { CUDA_CHECK(cudaEventDestroy(event)); }
    std::fprintf(stderr,
                 "FFN restore: %zu matrices %zu blocks byte-identical, %zu -> %zu bytes; "
                 "raw %.3f ms compact %.3f ms restore %.3f ms\n",
                 transport_.size(), raw / 144, raw, compact, ms[0], ms[1], ms[2]);
}

void HostRows::project(int tag, const __nv_bfloat16* x, int t, float* out, cudaStream_t stream,
                       WorkspaceArena* workspace, const std::function<void()>* beside) {
    const Job& job = jobs_.at(std::size_t(tag));
    if (t <= 0 || t > options_.max_tokens) {
        throw std::invalid_argument("host rows: " + std::to_string(t) + " columns exceed " +
                                    std::to_string(options_.max_tokens));
    }
    check();
    const auto resident_data = [&](std::size_t i) -> const void* {
        if (const auto* v = transport(job.parts[i].data, true)) {
            if (prepared_gate_ != job.resident[i]) {
                kernels::restore_ffn(job.resident[i], restore_space_, v->blocks, v->entropy, stream);
            }
            prepared_gate_ = nullptr;
            return restore_space_;
        }
        return job.resident[i];
    };
    if (job.split && job.cpu_rows == 0 && workspace != nullptr &&
        t <= ops::gguf::kWideVectorColumns) {
        // Every row of this projection is the GPU's, from the card's own memory: the product runs
        // here with the bits of a one-column call and nothing crosses to the host.
        const ops::detail::GgufColumnsAlone alone(true);
        const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {job.k, t});
        std::vector<Weight> heads(job.parts.size());
        std::vector<ops::detail::GgufProduct> products;
        for (std::size_t i = 0; i < job.parts.size(); ++i) {
            heads[i]   = job.mapped[i];
            heads[i].n = job.gpu_rows[i];
            if (job.resident[i] != nullptr) { heads[i].qdata = resident_data(i); }
            ops::detail::GgufProduct p;
            p.weight   = &heads[i];
            p.row      = job.offsets[i];
            p.f32      = out;
            p.f32_rows = job.rows;
            products.push_back(p);
        }
        ops::detail::gguf_project(in, products, *workspace, stream);
        if (beside != nullptr) { (*beside)(); }
        account_device(tag, t, 0, job.bytes, job.bytes, stream);
        calls_.fetch_add(1, std::memory_order_relaxed);
        columns_.fetch_add(std::uint64_t(t), std::memory_order_relaxed);
        logical_bytes_.fetch_add(job.bytes, std::memory_order_relaxed);
        gpu_resident_bytes_.fetch_add(job.bytes, std::memory_order_relaxed);
        account_width(t, 0, 0, job.bytes, job.bytes, 0);
        return;
    }
    if (job.is_stq_job) {
        CUDA_CHECK(cudaMemcpyAsync(input_->data(), x, std::size_t(t) * std::size_t(job.k) * 2,
                                   cudaMemcpyDeviceToHost, stream));
    } else {
        ops::gguf::quantize_vector_activation(x, job.k, t, nullptr, activation_.p, stream);
        // The worker reads the activation once this copy has landed: the publish follows it.
        CUDA_CHECK(cudaMemcpyAsync(input_->data(), activation_.p,
                                   ops::gguf::vector_activation_bytes(job.k, t),
                                   cudaMemcpyDeviceToHost, stream));
    }
    const bool share = job.split && workspace != nullptr &&
                       t <= ops::gguf::kWideVectorColumns;
    handshake_->publish(std::uint32_t(tag), std::uint32_t(t), share ? 1U : 0U, stream);
    if (share) {
        // Sluice's pinned H2D prefetch (engine.cpp), here for the GPU row
        // prefixes. A graph branch overlaps their transfer with the product
        // already resident on the card. Direct mapped reads remain available
        // when no prompt scratch is free.
        const ops::detail::GgufColumnsAlone alone(true);
        const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {job.k, t});
        std::vector<Weight> heads(job.parts.size());
        std::vector<ops::detail::GgufProduct> products, resident;
        std::uint64_t device_resident = 0;
        for (std::size_t i = 0; i < job.parts.size(); ++i) {
            if (job.gpu_rows[i] == 0) { continue; }
            heads[i]   = job.mapped[i];
            heads[i].n = job.gpu_rows[i];
            ops::detail::GgufProduct p;
            p.weight   = &heads[i];
            p.row      = job.offsets[i];
            p.f32      = out;
            p.f32_rows = job.rows;
            if (job.resident[i] != nullptr) {
                heads[i].qdata = resident_data(i);
                device_resident += std::uint64_t(job.parts[i].row_bytes) *
                                   std::uint64_t(job.resident_rows[i]);
                resident.push_back(p);
            } else {
                products.push_back(p);
            }
        }
        // The previous gate is consumed. Restore the following layer's gate
        // alongside the down row copy and the CPU product, using the existing
        // graph fork. Capture is invalidated whenever the KV loan changes.
        GraphBranch restore;
        if (job.next_gate >= 0) {
            const auto& gate = jobs_[std::size_t(job.next_gate)];
            if (gate.resident[0]) {
                if (const auto* v = transport(gate.parts[0].data, true)) {
                    const auto from = capturing(stream) ? capture_dependencies(stream)
                                                        : CaptureDependencies{};
                    restore.fork(stream, from, [&] {
                        kernels::restore_ffn(gate.resident[0], restore_space_, v->blocks,
                                             v->entropy, stream);
                    });
                    prepared_gate_ = gate.resident[0];
                }
            }
        }
        GraphBranch copies;
        if (!products.empty() && job.share_bytes - device_resident <= row_staging_.bytes) {
            const auto stage = [&] {
                auto* dst = static_cast<std::byte*>(row_staging_.data);
                for (std::size_t i = 0; i < job.parts.size(); ++i) {
                    if (job.resident[i] || !job.gpu_rows[i]) { continue; }
                    const auto bytes = std::size_t(job.gpu_rows[i]) * job.parts[i].row_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(dst, job.parts[i].data, bytes,
                                               cudaMemcpyHostToDevice, stream));
                    heads[i].qdata = dst;
                    dst += bytes;
                }
            };
            if (resident.empty()) {
                stage();
            } else {
                const auto from = capturing(stream) ? capture_dependencies(stream)
                                                    : CaptureDependencies{};
                copies.fork(stream, from, stage);
            }
        }
        const void* qact = job.is_stq_job ? nullptr : activation_.p;
        if (!resident.empty()) {
            ops::detail::gguf_project(in, resident, *workspace, stream, qact);
        }
        copies.join(stream);
        if (!products.empty()) {
            ops::detail::gguf_project(in, products, *workspace, stream, qact);
        }
        if (beside != nullptr) { (*beside)(); }
        restore.join(stream);
        account_device(tag, t, job.share_bytes - device_resident, device_resident, job.bytes,
                       stream);
        handshake_->wait_prepared(stream);
        // Land only the CPU's rows directly in their final columns. The pinned output has
        // the same pitch as the device product, including the holes the GPU filled.
        for (std::size_t i = 0; i < job.parts.size(); ++i) {
            const int first = job.offsets[i] + job.gpu_rows[i];
            const int count = job.parts[i].rows - job.gpu_rows[i];
            if (count == 0) { continue; }
            CUDA_CHECK(cudaMemcpy2DAsync(out + first, std::size_t(job.rows) * 4,
                                         static_cast<const float*>(output_->data()) + first,
                                         std::size_t(job.rows) * 4, std::size_t(count) * 4,
                                          std::size_t(t), cudaMemcpyHostToDevice, stream));
        }
        return;
    }
    if (beside != nullptr) { (*beside)(); }
    handshake_->wait_prepared(stream);
    CUDA_CHECK(cudaMemcpyAsync(out, output_->data(), std::size_t(job.rows) * std::size_t(t) * 4,
                               cudaMemcpyHostToDevice, stream));
}

void HostRows::serve(const CudaHostHandshake::Request& request) {
    std::lock_guard lock(state_mutex_);
    const auto started = std::chrono::steady_clock::now();
    const Job& job     = jobs_.at(request.tag);
    const int t        = int(request.width);
    const auto* base = static_cast<const std::int8_t*>(input_->data());
    const auto* ds = reinterpret_cast<const std::uint16_t*>(
        base + ops::gguf::vector_activation_scales_offset(job.k, t));
    auto* y = static_cast<float*>(output_->data());
    const bool shared = job.split && request.flags != 0;
    const std::vector<RowTask>& tasks = shared ? job.tasks : job.whole_tasks;
    const bool tiled_path = !job.tiled.empty();
    if (job.is_stq_job) {
        const auto* bf16 = static_cast<const std::uint16_t*>(input_->data());
        for (const auto& basis : job.stq_unique_bases) {
            ops::StqCpuActivation& act = stq_activations_.at(basis.get());
            act.fit(t, job.k);
            if (t >= 2) {
                pool_->run(std::size_t(t), [&](std::size_t tok) {
                    thread_local std::vector<std::int8_t> codes;
                    thread_local std::vector<float> space;
                    codes.resize(std::size_t(job.k));
                    const float scale =
                        basis->quantize(bf16 + tok * std::size_t(job.k), codes.data(), space);
                    act.set(int(tok), codes.data(), scale);
                });
            } else {
                thread_local std::vector<std::int8_t> codes;
                thread_local std::vector<float> space;
                codes.resize(std::size_t(job.k));
                const float scale = basis->quantize(bf16, codes.data(), space);
                act.set(0, codes.data(), scale);
            }
        }
        pool_->run(tasks.size(), [&](std::size_t i) {
            const RowTask& task = tasks[i];
            const ops::StqCpuActivation& act =
                stq_activations_.at(job.stq_part_bases[task.part].get());
            ops::stq_cpu_rows(job.stq_parts[task.part], act, task.begin, task.end,
                              y + job.offsets[task.part], std::size_t(job.rows), backend_);
        });
    } else if (tiled_path) {
        ops::GgufCpuActivation& x = activations_.at({job.k, QType::GGUF_Q4_K});
        std::int8_t* codes = interleaved_.at(job.k).data();
        x.load_q4k_tiles(base, ds, t, codes);
        pool_->run(tasks.size(), [&](std::size_t i) {
            thread_local std::vector<float> scratch;
            if (scratch.size() < ops::q4k_tiled_scratch_floats(t)) {
                scratch.resize(ops::q4k_tiled_scratch_floats(options_.max_tokens));
            }
            const RowTask& task = tasks[i];
            ops::q4k_tiled_rows(job.tiled[task.part], codes, x, task.begin, task.end,
                                y + job.offsets[task.part], std::size_t(job.rows), scratch.data(), true);
        });
    } else {
        std::vector<int> columns(static_cast<std::size_t>(t));
        std::iota(columns.begin(), columns.end(), 0);
        for (QType fmt : job.unique_formats) {
            activations_.at({job.k, fmt}).load_q8_1(fmt, base, ds, columns);
        }
        pool_->run(tasks.size(), [&](std::size_t i) {
            const RowTask& task = tasks[i];
            const auto& part = job.parts[task.part];
            ops::gguf_cpu_rows(part, activations_.at({job.k, part.format}), task.begin, task.end,
                               y + job.offsets[task.part], std::size_t(job.rows), backend_);
        });
    }
    calls_.fetch_add(1, std::memory_order_relaxed);
    columns_.fetch_add(std::uint64_t(t), std::memory_order_relaxed);
    logical_bytes_.fetch_add(job.bytes, std::memory_order_relaxed);
    std::uint64_t cpu_original = 0, cpu_compact = 0;
    for (std::size_t i = 0; i < job.parts.size(); ++i) {
        const int rows = shared ? job.parts[i].rows - job.gpu_rows[i] : job.parts[i].rows;
        cpu_original += std::uint64_t(job.parts[i].row_bytes) * std::uint64_t(rows);
        cpu_compact += std::uint64_t(job.cpu_row_bytes[i]) * std::uint64_t(rows);
    }
    std::uint64_t accounted_cpu = tiled_path ? cpu_compact : cpu_original;
    std::uint64_t accounted_mapped = 0, accounted_resident = 0;
    if (shared) {
        // The CPU took its rows; the GPU took the share, from its own memory where a device copy
        // exists and over the bus from pinned host memory otherwise.
        cpu_bytes_.fetch_add(accounted_cpu, std::memory_order_relaxed);
        for (std::size_t i = 0; i < job.parts.size(); ++i) {
            if (job.resident[i] == nullptr) { continue; }
            accounted_resident += std::uint64_t(job.parts[i].row_bytes) *
                                  std::uint64_t(job.resident_rows[i]);
        }
        accounted_mapped = job.share_bytes - accounted_resident;
        gpu_resident_bytes_.fetch_add(accounted_resident, std::memory_order_relaxed);
        gpu_mapped_bytes_.fetch_add(accounted_mapped, std::memory_order_relaxed);
    } else {
        // Every row on the CPU: no GPU share or too wide for the vector kernels.
        cpu_bytes_.fetch_add(accounted_cpu, std::memory_order_relaxed);
    }
    const std::uint64_t elapsed_ns = std::uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                              started)
            .count());
    account_width(t, accounted_cpu, accounted_mapped, accounted_resident, job.bytes, elapsed_ns);
    cpu_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
}

void HostRows::account_device(int tag, int tokens, std::uint64_t mapped_bytes,
                              std::uint64_t resident_bytes, std::uint64_t logical_bytes,
                              cudaStream_t stream) {
    if (!device_stats_) { return; }
    if (tag < 0 || tag >= kDeviceStatJobs) {
        throw std::out_of_range("host rows: device accounting tag");
    }
    kernels::account_host_rows(static_cast<unsigned long long*>(device_counters_.p), tag, tokens,
                               mapped_bytes, resident_bytes, logical_bytes, stream);
}

void HostRows::account_width(int tokens, std::uint64_t cpu_bytes, std::uint64_t mapped_bytes,
                             std::uint64_t resident_bytes, std::uint64_t logical_bytes,
                             std::uint64_t cpu_ns) noexcept {
    if (tokens <= 0 || tokens > kWidthStats) { return; }
    const std::size_t at = std::size_t(tokens);
    width_calls_[at].fetch_add(1, std::memory_order_relaxed);
    width_columns_[at].fetch_add(std::uint64_t(tokens), std::memory_order_relaxed);
    width_cpu_bytes_[at].fetch_add(cpu_bytes, std::memory_order_relaxed);
    width_mapped_bytes_[at].fetch_add(mapped_bytes, std::memory_order_relaxed);
    width_resident_bytes_[at].fetch_add(resident_bytes, std::memory_order_relaxed);
    width_logical_bytes_[at].fetch_add(logical_bytes, std::memory_order_relaxed);
    width_cpu_ns_[at].fetch_add(cpu_ns, std::memory_order_relaxed);
}

void HostRows::run() {
    DeviceBinding bind(device_);
    std::uint32_t served = 0;
    bool spinning        = false;
    auto active_until    = std::chrono::steady_clock::now();
    while (!stopping_.load(std::memory_order_acquire)) {
        const auto request = handshake_->pending(served);
        const auto now     = std::chrono::steady_clock::now();
        if (!request) {
            if (spinning && now >= active_until) {
                pool_->spin(false);
                spinning = false;
            }
            if (now < active_until) {
                spin_hint();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            continue;
        }
        if (!spinning) {
            pool_->spin(true);
            spinning = true;
        }
        handshake_->phase("computing host rows");
        try {
            serve(*request);
        } catch (...) {
            std::lock_guard lock(failure_mutex_);
            if (!failure_) { failure_ = std::current_exception(); }
        }
        handshake_->prepared(request->sequence);
        served = request->sequence;
        handshake_->phase("waiting for a request");
        active_until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
    }
    if (spinning) { pool_->spin(false); }
}

void HostRows::set_resident(int tag, std::size_t part, int rows, const void* device_qdata) {
    std::lock_guard lock(state_mutex_);
    Job& job = jobs_.at(std::size_t(tag));
    if (part >= job.parts.size() || rows <= 0 || rows > job.gpu_rows[part]) {
        throw std::invalid_argument("host rows: a device copy must cover the GPU's rows of a part");
    }
    resident_bytes_ += std::uint64_t(job.parts[part].row_bytes) * std::uint64_t(rows);
    job.resident[part]      = device_qdata;
    job.resident_rows[part] = rows;
}

void HostRows::release_resident() {
    std::lock_guard lock(state_mutex_);
    resident_bytes_ = 0;
    for (Job& job : jobs_) {
        for (std::size_t i = 0; i < job.resident.size(); ++i) {
            job.resident[i]      = nullptr;
            job.resident_rows[i] = 0;
            job.gpu_rows[i]      = job.default_gpu_rows[i];
        }
        rebuild_tasks(job);
    }
}

HostRowsStats HostRows::stats() const {
    return {calls_.load(),          columns_.load(),         cpu_bytes_.load(),
            gpu_mapped_bytes_.load(), gpu_resident_bytes_.load(), logical_bytes_.load(),
            double(cpu_ns_.load()) * 1e-9};
}

void HostRows::check() const {
    std::lock_guard lock(failure_mutex_);
    if (failure_) { std::rethrow_exception(failure_); }
}

} // namespace ninfer::models::muse_glimmer
