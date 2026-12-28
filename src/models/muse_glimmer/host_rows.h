#pragma once

// AW1 Glimmer (alienware-4070 branch): dense GGUF projections whose matrices live in mapped pinned
// host memory (--host-layers-from), computed on CPU threads instead of read by the GPU over PCIe.
//
// A projection call quantizes its BF16 input on the GPU exactly as the GPU's vector product does
// (gguf::quantize_vector_activation), copies the q8_1 activation to pinned host memory and
// publishes a request through a CudaHostHandshake (the mechanism ExpertDelivery uses for
// Inkling's host experts). The worker reloads that activation bit for bit (GgufCpuActivation::
// load_q8_1), runs ops::gguf_cpu_rows -- the GPU vector kernels' arithmetic, bit for bit per
// column -- over a CpuSpinPool that takes the performance cores first, in row_tasks of the
// owner's P/E granularity (per_thread), and marks the request prepared. The stream waits for it
// (a device-side poll inside a captured CUDA graph, a host wait otherwise) and copies the FP32
// rows back. Every column of a multi-column call (a DFlash2 verification) gets the bits of a
// one-column call, and each matrix's stored bytes are read once per call whatever its width
// (kMaxTokens columns a pass of the CPU rows).
//
// Shared-core mechanism, separable from the Muse backend: it knows matrices, widths and a stream.

#include "core/cpu_spin_pool.h"
#include "core/cuda_host_handshake.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "core/arena.h"
#include "core/weight.h"
#include "ops/moe_experts/gguf_cpu_q4k_tiled.h"
#include "ops/moe_experts/gguf_expert_cpu.h"
#include "ops/moe_experts/stq_expert_cpu.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace ninfer::models::muse_glimmer {

struct HostRowsOptions {
    // Pool threads, the serving thread included (16 measured best on the i9-14900HX: 8 P-cores
    // and 8 of the E-cores, no SMT siblings).
    std::uint32_t threads = 20;
    // row_tasks granularity: more, smaller tasks shorten the E-cores' tail.
    std::uint32_t per_thread = 6;
    // The widest call (columns).
    int max_tokens = 32;
};

struct HostRowsStats {
    std::uint64_t calls = 0, columns = 0;
    // The bytes each execution path actually read, counted per call from the rows that path took.
    // `logical_bytes` is the whole matrix whoever reads it, which is what the M2 counter reported;
    // it is not a DRAM traffic figure and no ceiling may be read from it.
    std::uint64_t cpu_bytes = 0;          // read from host DRAM by the CPU threads
    std::uint64_t gpu_mapped_bytes = 0;   // read by the GPU over the bus from mapped host memory
    std::uint64_t gpu_resident_bytes = 0; // read by the GPU from its own memory
    std::uint64_t logical_bytes = 0;
    double cpu_seconds = 0;
};

class HostRows {
public:
    // `max_k`: the widest input of any registered projection; `max_rows`: the most output rows.
    HostRows(const RankContext& rank, HostRowsOptions options, int max_k, int max_rows);
    ~HostRows();
    HostRows(const HostRows&)            = delete;
    HostRows& operator=(const HostRows&) = delete;

    // Whether the CPU computes products of `w`: GGUF blocks of a format with CPU rows.
    [[nodiscard]] static bool takes(const Weight& w) noexcept;
    // A projection of `parts` (one input, one block format), their rows one after another in the
    // output. Before the first project(). Returns its tag.
    int add(std::span<const Weight* const> parts);
    [[nodiscard]] int rows(int tag) const { return jobs_.at(std::size_t(tag)).rows; }
    [[nodiscard]] int k(int tag) const { return jobs_.at(std::size_t(tag)).k; }
    [[nodiscard]] std::uint64_t bytes(int tag) const { return jobs_.at(std::size_t(tag)).bytes; }
    [[nodiscard]] int max_tokens() const noexcept { return options_.max_tokens; }
    // True only after the CPU repacker has inspected every block of every part.
    [[nodiscard]] bool uniform_q4k(int tag) const;
    // Independent of the CPU panel view. Only a complete gate can be compact
    // in a resident product; one reserved decode scratch matrix suffices.
    struct Transport {
        PinnedHostBuffer data;
        int blocks;
        bool entropy, gate;
    };
    void pack_ffn(int tag, bool gate_up, bool entropy, bool compact_gates);
    const Transport* transport(const void* host, bool resident = false) const {
        auto it = transport_.find(host);
        return it == transport_.end() || (resident && !it->second.gate) ? nullptr : &it->second;
    }
    void verify_transport(cudaStream_t stream) const;
    void set_restore_space(void* p) { restore_space_ = p; }
    void begin_pass() { prepared_gate_ = nullptr; }
    void link_gate(int down, int gate) { jobs_.at(std::size_t(down)).next_gate = gate; }

    // On `stream`: out[c * rows(tag) + r] = row r of the projection . column c of x (BF16
    // [t][k(tag)]), for t columns. Capturable. With a GPU share, `workspace` holds its scratch.
    // `beside` (AW1 M2: a mixed projection's device matrices) is issued on `stream` after the
    // request is published, so the GPU runs it while the CPU computes.
    void project(int tag, const __nv_bfloat16* x, int t, float* out, cudaStream_t stream,
                 WorkspaceArena* workspace = nullptr,
                 const std::function<void()>* beside = nullptr);

    [[nodiscard]] HostRowsStats stats() const;
    // The matrices of a projection, for the caller that sizes a device loan.
    [[nodiscard]] std::size_t parts(int tag) const { return jobs_.at(std::size_t(tag)).parts.size(); }
    [[nodiscard]] int part_rows(int tag, std::size_t part) const {
        return jobs_.at(std::size_t(tag)).parts.at(part).rows;
    }
    [[nodiscard]] std::uint64_t part_bytes(int tag, std::size_t part) const {
        return static_cast<std::uint64_t>(jobs_.at(std::size_t(tag)).parts.at(part).row_bytes) *
               static_cast<std::uint64_t>(jobs_.at(std::size_t(tag)).parts.at(part).rows);
    }
    [[nodiscard]] const std::uint8_t* part_host(int tag, std::size_t part) const {
        return jobs_.at(std::size_t(tag)).parts.at(part).data;
    }
    [[nodiscard]] QType part_qtype(int tag, std::size_t part) const {
        return jobs_.at(std::size_t(tag)).parts.at(part).format;
    }
    // A device copy of the first `rows` rows of `part` of `tag` at `device_qdata` (`rows` *
    // row_bytes bytes, already there). Those rows leave the CPU's share.
    void set_resident(int tag, std::size_t part, int rows, const void* device_qdata);
    // Gives every device copy back and restores the default GPU row share, atomically with
    // respect to the worker's serve().
    void release_resident();
    // The rows of `part` of `tag` the GPU takes (0..its rows). A whole matrix on the GPU leaves the
    // CPU nothing to do for it, and project() then skips the handshake altogether.
    void set_share(int tag, std::size_t part, int rows);
    [[nodiscard]] int share(int tag, std::size_t part) const {
        return jobs_.at(std::size_t(tag)).gpu_rows.at(part);
    }
    [[nodiscard]] int resident_rows(int tag, std::size_t part) const {
        return jobs_.at(std::size_t(tag)).resident_rows.at(part);
    }
    [[nodiscard]] std::uint64_t resident_bytes() const noexcept { return resident_bytes_; }
    // Contiguous staging for the GPU's nonresident row prefixes, unused by
    // the prompt while HostRows is active. Bind before graph capture.
    void set_row_staging(DeviceSpan space) noexcept { row_staging_ = space; }
    // Rethrows a worker failure.
    void check() const;

private:
    struct Job {
        int next_gate = -1;
        std::vector<ops::GgufCpuMatrix> parts;
        // The same matrices repacked for q4k_tiled_rows (empty: gguf_cpu_rows), in the layout
        // NINFER_HOST_ROWS_LAYOUT names (default split134), or the 144-byte layout where a matrix
        // has a block the compact one cannot hold.
        std::vector<ops::Q4KTiledMatrix> tiled;
        // The GPU's rows of each part (its first ones), and each part's mapped Weight.
        std::vector<int> gpu_rows;
        std::vector<int> default_gpu_rows;
        std::vector<Weight> mapped;
        // A device copy of each part's first `resident_rows` rows, or nullptr: the GPU product
        // reads those from its own memory and the CPU never reads them from host DRAM.
        std::vector<const void*> resident;
        std::vector<int> resident_rows;
        std::uint64_t cpu_bytes = 0;   // compact bytes of the rows the CPU takes with a GPU share
        std::uint64_t share_bytes = 0; // original bytes of the rows the GPU takes
        std::vector<std::int64_t> cpu_row_bytes; // executed bytes per row, by part and layout
        int cpu_rows = 0;
        bool split = false;
        std::vector<int> offsets;
        std::vector<RowTask> tasks;
        std::vector<RowTask> whole_tasks; // every row on the CPU (calls the GPU takes no share of)
        int rows = 0, k = 0;
        QType format = QType::GGUF_Q4_K;
        std::vector<QType> unique_formats;
        bool is_stq_job = false;
        std::vector<ops::StqCpuMatrix> stq_parts;
        std::vector<std::shared_ptr<const ops::StqCpuBasis>> stq_part_bases;
        std::vector<std::shared_ptr<const ops::StqCpuBasis>> stq_unique_bases;
        std::uint64_t bytes = 0;
    };

    void run();
    void serve(const CudaHostHandshake::Request& request);
    void account_device(int tag, int tokens, std::uint64_t mapped_bytes,
                        std::uint64_t resident_bytes, std::uint64_t logical_bytes,
                        cudaStream_t stream);
    void account_width(int tokens, std::uint64_t cpu_bytes, std::uint64_t mapped_bytes,
                       std::uint64_t resident_bytes, std::uint64_t logical_bytes,
                       std::uint64_t cpu_ns) noexcept;
    // Derives the offsets, the byte counts and the row tasks from each part's GPU share.
    void rebuild_tasks(Job& job);
    // Repacks one matrix into the chosen layout, on the pool; the caller keeps the buffer alive in
    // repacked_. Logs the layout, its bytes and any matrix that fell back.
    ops::Q4KTiledMatrix repack(const ops::GgufCpuMatrix& part);

    HostRowsOptions options_;
    int device_ = 0;
    int max_k_ = 0, max_rows_ = 0;
    ops::GgufCpuBackend backend_ = ops::GgufCpuBackend::Automatic;
    std::vector<Job> jobs_;
    std::map<std::pair<int, QType>, ops::GgufCpuActivation> activations_; // by (k, QType)
    std::vector<std::pair<std::pair<int, RpbhInput>, std::shared_ptr<const ops::StqCpuBasis>>> stq_bases_;
    std::map<const ops::StqCpuBasis*, ops::StqCpuActivation> stq_activations_;
    std::vector<std::vector<std::uint16_t>> stq_host_norms_;
    // Tiled Q4_K rows: whether they run, the repacked weights, the interleaved codes (by k).
    bool tiled_ = false;
    ops::Q4KTiledLayout layout_ = ops::Q4KTiledLayout::Split134;
    std::uint64_t repacked_bytes_ = 0, stored_bytes_ = 0, nonuniform_blocks_ = 0;
    std::uint64_t fallback_matrices_ = 0;
    double gpu_share_ = 0.09;
    int spin_us_ = 2000;
    std::vector<std::unique_ptr<PinnedHostBuffer>> repacked_;
    // Split132 tables, one per repacked matrix; their buffers do not move when this vector
    // grows, so a Q4KTiledMatrix may keep pointing at one.
    std::vector<std::vector<std::uint32_t>> tables_;
    std::map<int, std::vector<std::int8_t>> interleaved_;
    DeviceBuffer sequence_;   // the handshake's device word
    DeviceBuffer activation_; // the GPU's quantized input
    DeviceSpan row_staging_{};
    std::map<const void*, Transport> transport_;
    void* restore_space_ = nullptr;
    const void* prepared_gate_ = nullptr;
    std::unique_ptr<PinnedHostBuffer> input_, output_;
    DeviceBuffer device_counters_; // opt-in accounting, five uint64 values per tag
    bool device_stats_ = false;
    static constexpr int kDeviceStatJobs = 256;
    std::size_t input_bytes_ = 0;
    std::unique_ptr<CudaHostHandshake> handshake_;
    std::unique_ptr<CpuSpinPool> pool_;
    std::thread worker_;
    std::atomic<bool> stopping_{false};
    mutable std::mutex failure_mutex_;
    std::exception_ptr failure_;
    std::atomic<std::uint64_t> calls_{0}, columns_{0}, cpu_bytes_{0}, gpu_mapped_bytes_{0},
        gpu_resident_bytes_{0}, logical_bytes_{0}, cpu_ns_{0};
    static constexpr int kWidthStats = 256;
    std::array<std::atomic<std::uint64_t>, kWidthStats + 1> width_calls_{}, width_columns_{},
        width_cpu_bytes_{}, width_mapped_bytes_{}, width_resident_bytes_{}, width_logical_bytes_{},
        width_cpu_ns_{};
    std::uint64_t resident_bytes_ = 0;
    mutable std::mutex state_mutex_;
};

} // namespace ninfer::models::muse_glimmer
