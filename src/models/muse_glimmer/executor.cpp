#include "models/dspine/proposal_tree.h"
#include "models/muse_glimmer/executor.h"
#include "models/muse_glimmer/lora.h"

#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/growable_region.h"
#include "core/host_copy.h"
#include "core/image_blocks.h"
#include "core/paged_kv_page.h"
#include "core/pdl_scope.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/vmm.h"
#include "core/weight_view.h"
#include "models/dspine/runtime.h"
#include "models/kv_page_pool.h"
#include "models/muse_glimmer/host_rows.h"
#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/rank_team.h"
#include "models/muse_glimmer/vision.h"
#include "models/muse_glimmer/vision_kernels.h"
#include "models/sealed_sequences.h"
#include "models/weight_read_ahead.h"
#include "ninfer/ops/batch_rows.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/cast.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_policy.h"
#include "ninfer/ops/nvfp4_decode.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/weight_input.h"
#include "ops/common/device_route_lookup.h"
#include "ops/kv_cache/row128_rotate.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/ggml_fattn.h"
#include "ops/linear/gguf/ggml_mmq_q4_k.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/gguf/scaled_hadamard.h"
#include "ops/linear_swiglu/q4cublas/cublas_prefill_gate.h"
#include "ops/linear_swiglu/q4cublas/w4_cublas_prefill.h"
#include "runtime/contract/mtp_adaptive.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <map>
#include <unordered_map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::muse_glimmer {
namespace {

namespace gguf = ops::gguf;

constexpr std::size_t kAlign = 256;

std::size_t round_up(std::size_t value, std::size_t to) { return (value + to - 1) / to * to; }

const float* fp32(const Model& model, WeightId id, std::int32_t count) {
    const Tensor tensor = weight_tensor(model.weight(id).view, {count});
    if (tensor.dtype != DType::FP32) {
        throw std::invalid_argument(model.weight(id).name + " must be stored as fp32");
    }
    return static_cast<const float*>(tensor.data);
}

// The projection of `ids`, rows of one stored parent when there are several; `a16` keeps its
// activations BF16 whatever its recipe permits.
ops::SingleProjectionWeight projection(const Model& model, std::initializer_list<WeightId> ids,
                                       bool a16 = false) {
    std::vector<ops::WeightInput> inputs;
    for (const WeightId id : ids) { inputs.push_back(model.input(id)); }
    if (inputs.size() > 1 && !ops::joins(inputs)) {
        throw std::invalid_argument("muse_glimmer: projection parts are not one stored parent");
    }
    ops::SingleProjectionWeight w =
        inputs.size() == 1 ? ops::prepare_linear_weight(inputs.front())
                           : ops::prepare_linear_weight(std::span<const ops::WeightInput>(inputs));
    if (a16) { w.policy = ops::LinearPolicy::A16Only; }
    return w;
}

// An NVFP4 projection of whole 128-row tiles and 64-value groups, which the int8 tensor cores take.
bool takes_nvfp4_int8(const ops::SingleProjectionWeight& w) {
    return w.weight.qtype == QType::NVFP4 && w.weight.n % 128 == 0 && w.weight.k % 64 == 0;
}

// --nvfp4-w4a8-int: such a projection runs on the int8 tensor cores at every width.
void route_nvfp4_int8(ops::SingleProjectionWeight& w) {
    if (takes_nvfp4_int8(w)) { w.policy = ops::LinearPolicy::AllowNvfp4Int8; }
}

// Whether some call of first..last rows multiplies projection w by BF16 rows through cuBLAS, as the
// card's profile chooses among the A16 routes.
bool takes_exact_cublas(const ops::SingleProjectionWeight& w, int first, int last) {
    return w.policy == ops::LinearPolicy::A16Only && ops::detail::nvfp4_cublas_supported(w.weight) &&
           ops::detail::nvfp4_cublas_exact_takes(w.weight.n, w.weight.k, first, last);
}

// --int4-w4a8: a packed INT4 projection in the tensor cores' order takes INT8 activations at every
// width.
void route_int4_int8(ops::SingleProjectionWeight& w) {
    if (w.weight.qtype == QType::FRACTIONAL_Q4_G256_MMA) {
        w.policy = ops::LinearPolicy::AllowA8Int;
    }
}

// The rows of several projections of one input, one part after the other: one part where they are
// rows of one stored parent (the release's formats), a part per projection where each is a matrix
// of its own (a GGUF's blocks and STQ tiles, whose format differs from matrix to matrix, and what
// stands beside them).
struct JointProjection {
    std::vector<ops::SingleProjectionWeight> parts;
    int rows = 0;

    [[nodiscard]] bool nvfp4() const {
        return parts.size() == 1 && parts.front().weight.qtype == QType::NVFP4;
    }
};

JointProjection joint_projection(const Model& model, std::initializer_list<WeightId> ids,
                                 bool a16 = false) {
    JointProjection out;
    const auto stored = [&](WeightId id) {
        return contiguous_weight_region(model.weight(id).view).parent->geometry.format;
    };
    const auto some = [&](bool (*format)(QType)) {
        return std::any_of(ids.begin(), ids.end(), [&](WeightId id) { return format(stored(id)); });
    };
    if (some(is_stq)) {
        // Neighbours of one width may be rows of one parent; a matrix of another format is one.
        for (auto first = ids.begin(); first != ids.end();) {
            if (!is_stq(stored(*first))) {
                out.parts.push_back(projection(model, {*first++}, a16));
                continue;
            }
            std::vector<ops::WeightInput> run{model.input(*first++)};
            for (; first != ids.end(); ++first) {
                run.push_back(model.input(*first));
                if (stored(*first) != stored(*(first - 1)) || !ops::joins(run)) {
                    run.pop_back();
                    break;
                }
            }
            out.parts.push_back(
                ops::prepare_linear_weight(std::span<const ops::WeightInput>(run)));
        }
    } else if (std::all_of(ids.begin(), ids.end(),
                           [&](WeightId id) { return is_gguf(stored(id)); })) {
        for (const WeightId id : ids) { out.parts.push_back(projection(model, {id}, a16)); }
    } else {
        out.parts.push_back(projection(model, ids, a16));
    }
    for (const auto& part : out.parts) { out.rows += part.weight.n; }
    return out;
}

// A context-sized cache plane: rows of `row_bytes`, `rows` of them for each owner (a sequence's
// KV heads), `position_bytes` a position, zeroed. Owned whole, or a growable region whose granules
// come from the shared KV page pool as far as each owner's grant reaches (Impl::back).
struct KvArea {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0, row_bytes = 0, position_bytes = 0;
    int rows = 0;

    KvArea() = default;
    KvArea(std::size_t owners, int rows_per_owner, std::size_t row, std::size_t position,
           const KvPagePool* pool = nullptr)
        : bytes(owners * std::size_t(rows_per_owner) * row), row_bytes(row),
          position_bytes(position), rows(rows_per_owner) {
        if (pool != nullptr) {
            region = GrowableRegion(bytes, pool->region_options());
            p      = region.data();
        } else {
            owned = DeviceBuffer(bytes);
            owned.fill(0);
            p = owned.p;
        }
    }
    // Device bytes the area holds whatever its owners reach (none: a pool's).
    [[nodiscard]] std::size_t fixed_bytes() const noexcept { return region ? 0 : bytes; }
};

struct LayerPlan {
    bool full = false;
    JointProjection qkvg, gate_up;
    ops::SingleProjectionWeight output, down;
    const float *input_norm = nullptr, *post_attention_norm = nullptr, *ffn_norm = nullptr,
                *post_ffn_norm = nullptr;
    kernels::TailDirections attention_lora{}, mlp_lora{};
    // The ablation's directions (null: none in this sublayer) and strengths.
    const float *attention_direction = nullptr, *mlp_direction = nullptr;
    float attention_strength = 0.0f, mlp_strength = 0.0f;
    // The F16 K and V caches: [sequences][kv heads][slots][D]. A quantized run's full block
    // (kv_format.h) stores its rows' codes and scales instead, K then V, each [sequences][kv
    // heads][slots][bytes of a row], seen by the kernels through k_plane and v_plane. A sealed
    // run's keeps its pages in k_codes and v_codes, a row a sequence, beside its edge store
    // (models/sealed_sequences.h).
    KvArea k, v;
    KvArea k_codes, k_scales, v_codes, v_scales;
    KvPlaneView k_plane, v_plane;
    DeviceBuffer edges;
    int slots = 0, ring = 0;
    std::int64_t seq_stride = 0, head_stride = 0; // elements of a cache (and of its staging)
    // The checkpoint of every sequence's rings, or of its edge store in a sealed full block
    // (snapshot()), allocated with the cache: K, then V.
    std::vector<DeviceBuffer> checkpoint;
};

// Graph keys: a decode step's rows, kVerifyKey + a verification's rows, kSealedVerifyKey + the
// rows of a sealed run's verification of several sequences (each a call of its own).
constexpr std::uint32_t kVerifyKey       = 1000;
constexpr std::uint32_t kSealedVerifyKey = 2000;
// A verification width may occur on both sides of the INT8 pairing threshold.
constexpr std::uint32_t kPairVerifyKey   = 3000;
constexpr std::uint32_t kTreeVerifyKey   = 4000;
// A divided drafter's proposal: this plus its own key (dflash2::Share::replay).
constexpr std::uint32_t kDraftKey = 1U << 24;

// The positions a sequence can take back beyond a round's drafts: its rings hold this many past
// the window (rewind_slack()).
constexpr std::uint32_t kRewindSlack = 64;

// The most sequences a drafter's call takes.
constexpr std::uint32_t kSpineRows = Executor::kMaxDraftedSequences;

// The head columns of one FP32 plane. A divided head takes as many, since a product's route, and so
// its rounding, follows its width.
constexpr int kHeadRows = 64;

struct GraphEntry {
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    bool warmed   = false; // ran once eagerly, so every kernel is loaded before the capture
    bool captured = false; // captured (on every rank of a team; rank 0 holds the executable)
};

} // namespace

struct Executor::Impl {
    const Model& model;
    DeviceContext& device;
    ExecutorOptions options;
    const TextConfig& config;
    cudaStream_t stream = nullptr;
    // Tensor parallelism: this Impl's rank of `team` (none: one device), its device, and how many
    // ranks hold KV heads (a prefix of them), whose partials an o-projection sums.
    std::size_t rank      = 0;
    RankTeam* team        = nullptr;
    int device_id         = 0;
    std::size_t attending = 1;
    std::uint64_t page_budget = 0; // this rank's bytes of the KV page pool
    // The drafter's window and whether it taps the final-normed rows, on every rank: a prompt
    // pass's control flow follows them, also where rank 0 alone holds the drafter.
    std::int64_t tap_window = 0;
    bool final_tap          = false;
    // Media reach this rank: rank 0 encodes them, and every rank takes their rows.
    bool receives_media           = false;
    std::size_t media_max_patches = 0;
    [[nodiscard]] bool root() const noexcept { return rank == 0; }

    // The rows of the prompt pass under way (0: none), which say whether a block matrix takes its
    // int8 form for it (int8_matrix). A pass of up to kNarrowPassRows rows exchanges FP32 partial
    // sums between the ranks.
    static constexpr int kNarrowPassRows = 64;
    int prompt_rows                      = 0;
    bool int8_prompts                    = false; // some matrix takes one in some pass of this rank

    // Whether the pass under way takes fast_prefill_int8_cores: not one of up to kNarrowPassRows
    // rows (the span that closes the reasoning, a short turn). The kernel pads its token tile to
    // 128 columns, and an RTX 4090 ran passes of 16 to 64 rows slower on it than on the default
    // route (docs/muse-glimmer.md#fast-prefill).
    [[nodiscard]] bool int8_core_pass() const noexcept {
        return options.fast_prefill_int8_cores && prompt_rows > kNarrowPassRows;
    }
    // How such a pass's partial sums cross between the ranks; FP32 in every other pass.
    TensorParallelPartials partials = TensorParallelPartials::Fp32;
    struct PromptRoutes {
        Impl& impl;
        PromptRoutes(Impl& i, int rows) : impl(i) {
            impl.prompt_rows = rows;
            if (rows > kNarrowPassRows) { impl.partials = impl.options.tensor_prompt_partials; }
        }
        ~PromptRoutes() {
            impl.prompt_rows = 0;
            impl.partials    = TensorParallelPartials::Fp32;
        }
        PromptRoutes(const PromptRoutes&)            = delete;
        PromptRoutes& operator=(const PromptRoutes&) = delete;
    };
    // A wide prompt pass over several ranks runs each exchange in runs of rows: a run's partials
    // cross on the ranks' side streams while their streams compute the next run
    // (RankTeam::exchange_piece). A run attends over the keys up to its own last row, as a shorter
    // chunk would; a pass of several sequences or branches, and one over quantized or sealed
    // keys, attends in one call per piece. A block leaves its MLP's exchange under way; the next
    // step on each run takes it back and adds it to the residual (settle).
    static constexpr int kRunRows = 256; // the narrowest run
    struct RowRun {
        int row  = 0;
        int rows = 0;
    };
    struct RowRuns {
        std::vector<RowRun> runs; // empty: whole exchanges
        std::ptrdiff_t block = -1; // the block whose MLP exchange is under way
        float* y         = nullptr; // [T][H], what the exchanges store
        float* h         = nullptr;
        __nv_bfloat16* x = nullptr;
        float* final_f32 = nullptr;
    };
    RowRuns piped;
    // The rows of each run of a pass of `t` rows: whole 64-row blocks, but for the last.
    [[nodiscard]] static int run_rows(int t) {
        const int count = std::min<int>(int(TensorParallelExchange::kPieces), t / kRunRows);
        return count < 2 ? t : int(round_up(std::size_t((t + count - 1) / count), 64));
    }
    int hidden = 0, query_heads = 0, kv_heads = 0, head_dim = 0, vocab = 0, padded_vocab = 0,
        ring = 0, global_slots = 0, window = 0, width = 0, qkvg_rows = 0;
    // A prompt chunk's sliding-window attention needs the window before it and the chunk itself:
    // a ring of prefill_ring slots that every sequence's chunks share, one block at a time
    // (staging_k/v), while each sequence keeps only its last `ring` positions (the window, a
    // round's drafts and kRewindSlack).
    int prefill_ring = 0;
    // The most drafts a verification takes per sequence: the drafter's or a context lookup's.
    std::uint32_t verify_drafts = 0;
    DeviceBuffer staging_k, staging_v;
    KvArea mask_full; // a prompt chunk's full-attention mask, [rows][full_slots]
    // The full blocks' KV storage. A quantized one's prompt chunk attends over F16 rows: one
    // sequence's full-attention keys and values, [kv heads][global_slots][D], decoded from a
    // block's planes up to the chunk's end (the chunk's own rows after they are stored), the
    // staging that a block after it decodes into again. Decode rows go through the workspace.
    KvFormat kv;
    DeviceBuffer full_stage_kv;
    bool full_stage_dirty = false;
    KvArea full_stage_k, full_stage_v;
    DeviceBuffer d_identity; // 0, 1, ...: a decode call's row r takes staging slot r
    // A sealed run's full blocks (kv.sealed()): their calls, and 0, kv_heads, 2 kv_heads, ...: the
    // slots that lay a call's staged keys and values out row by row.
    models::SealedSequences sealed;
    DeviceBuffer d_row_slots;
    float eps = 1e-5f, post_eps = 1e-8f, q_scale = 1.0f, multiplier = 1.0f, cap = 1.0f;
    // The shared KV page pool (ExecutorOptions::kv_page_budget_bytes) behind the full blocks'
    // areas, which give their granules back to it before it goes.
    std::unique_ptr<KvPagePool> pages;
    // Track B: device copies of whole host FFN matrices, mapped from the KV page pool's granules.
    // The pool's free granules are the memory no sequence's rows have reached, so a short context
    // lends them and a growing one takes them back; the GPU then reads those matrices from its own
    // memory and the CPU never reads those bytes from host DRAM.
    std::unique_ptr<GrowableRegion> loan;
    std::size_t loan_bytes = 0;
    // Stored host address -> byte offset. The tail may hold prompt intermediates until
    // we refill it on the same stream, before the next verification graph.
    std::unordered_map<const void*, std::size_t> loaned;
    std::size_t loan_keep = 0;
    std::size_t loan_limit = 0;
    struct IdleMatrix {
        int tag;
        std::size_t part;
        void* data;
    };
    struct PermanentSlice {
        int tag;
        std::size_t part;
        int rows;
        void* data;
    };
    DeviceBuffer vram_fill;
    std::vector<PermanentSlice> permanent_parts;
    std::unordered_map<const void*, const std::byte*> permanent_resident;
    std::vector<IdleMatrix> idle_matrices;
    bool idle_dirty = false;
    // Strata --prefill-head-alias adapted for fixed-VA dense spans: pinned host copy of
    // output_head weights so forward_span() can borrow output_head VRAM in-place (works with
    // sk4v4 where loan==nullptr and at 64K-128K context when KV fills the pool) without moving
    // virtual addresses or invalidating CUDA graphs.
    std::unique_ptr<PinnedHostBuffer> head_backup;
    std::size_t head_alias_bytes = 0;
    std::vector<LayerPlan> layers;
    kernels::TokenRows embedding;
    // The token table in a GGUF's blocks or in STQ tiles, read in place of `embedding`.
    std::optional<Weight> block_table;
    // The head, or this rank's rows [head_first, head_first + head_rows) of it where the ranks
    // divide it (Model::head_divided()), the first head_valid of them scored rows. Zero rows: rank
    // 0 runs the head alone.
    ops::SingleProjectionWeight head;
    ScaledHadamard table_scales;
    int head_first = 0, head_rows = 0, head_valid = 0;
    const float* final_norm = nullptr;
    DeviceBuffer inv_freq;
    std::vector<std::uint32_t> positions;
    // The position at which each sequence's rings last came from a prompt, a checkpoint or an
    // image: they hold the window before it and what the sequence wrote since (rewind()).
    std::vector<std::uint32_t> ring_floor;
    ImageFloors image_floors;
    // Device staging: tokens, positions, sequences for up to max(prefill_chunk, decode rows). A
    // branch pass's rows: d_slots, the position whose cache slot each takes; d_starts, its
    // branch's first row.
    DeviceBuffer d_tokens, d_positions, d_sequences, d_slots, d_starts;
    DeviceBuffer lora_vectors, lora_owners, lora_scales;
    std::vector<std::array<std::uint64_t, 2>> lora_keys;
    std::unique_ptr<PinnedHostBuffer> h_staging;
    // Recorded after the staging copies: the next stage() rewrites the pinned buffer only once
    // the previous copies have read it (a prompt chunk that keeps no logits is not synchronized).
    std::unique_ptr<CudaCompletionEvent> staged;
    DeviceBuffer logits_bf16;
    std::unique_ptr<WorkspaceArena> workspace;
    // AW1: the host-resident layers' projections on CPU threads (host_rows.h), by the first
    // weight's data pointer of each projection; null where every layer is on the device.
    std::unique_ptr<HostRows> host_rows;
    bool gguf_text_blocks = false; // the text blocks are GGUF matrices
    // AW1 M2 tensor-class residency (Model::placement()): one route per block projection, by the
    // projection object's address in `layers` (never by a weight pointer): the HostRows job of its
    // host matrices (-1: none), each part's stream unit (-1: on the device), and its class.
    enum class ProjectionClass : std::uint8_t { Qkvg, Output, GateUp, Down };
    struct Route {
        int tag = -1;
        std::vector<bool> host; // per part
        std::vector<int> units; // per part
        bool any_host = false, all_host = false;
        ProjectionClass cls = ProjectionClass::Qkvg;
        int layer = 0;
    };
    std::unordered_map<const void*, Route> placement_routes;
    // Wide prompt passes stream the host matrices through a device ring (adapted from M1's two
    // layer slots, themselves the vision overlay's pinned->device window): a unit is one host
    // matrix in execution order, copied on copy_stream as far ahead as the ring has room, and
    // released once its product has been issued.
    struct StreamUnit {
        const void* host = nullptr;
        std::size_t bytes = 0;
        cudaEvent_t landed = nullptr, done = nullptr;
        const void* resident = nullptr;
    };
    struct RingEntry {
        int unit = -1;
        std::size_t offset = 0, bytes = 0;
        bool released = false;
    };
    std::vector<StreamUnit> stream_units;
    DeviceBuffer stream_ring;
    std::size_t restore_bytes = 0;
    bool compact_gates = false;
    int restored[2] = {-1, -1};
    std::size_t ring_bytes = 0, ring_head = 0;
    std::deque<RingEntry> held; // the ring's matrices, oldest first
    int next_issue = 0;         // the next unit a pass copies ahead
    bool streaming = false, stream_logged = false;
    std::uint64_t ring_restarts = 0;
    // NINFER_M1_PROMPT_ORDER=1: M1's mixed prompt order (device matrices on their own route at
    // every width), the regression control against the M1 executable.
    bool m1_prompt_order = std::getenv("NINFER_M1_PROMPT_ORDER") != nullptr;
    cudaEvent_t ring_idle = nullptr;
    cudaStream_t copy_stream = nullptr;
    // Measured on AW1 (rows/serve-sr*.log): a cached turn of 25 new rows takes 0.79 s on the CPU
    // against 1.17 s streamed, 32 rows 1.04 s against 1.17 s; streaming wins from about 36.
    int stream_rows = 36;
    // Per class: [host-row calls, streamed calls, device calls of a class with host matrices],
    // and streamed bytes (NINFER_HOST_ROWS_STATS prints them).
    std::array<std::array<std::uint64_t, 3>, 4> route_calls{};
    std::uint64_t streamed_bytes = 0;
    std::size_t workspace_bytes = 0;
    // Whether the workspace holds BF16 rows for cuBLAS (nvfp4_cublas_exact), the one part of it that
    // prompt passes can do without.
    bool cublas_slabs = true;
    std::uint64_t kv_bytes      = 0;
    int decode_splits_full = 1, decode_splits_sliding = 1;
    std::array<bool, 2> paired_rows{}; // 8 and 16 rows
    std::map<std::uint32_t, GraphEntry> graphs;
    std::vector<std::uint32_t> verify_widths; // rows per sequence of the last verify()
    // The seconds of a round of several sequences by its rows in all, timed at startup.
    std::vector<std::pair<std::uint32_t, double>> shared_round_seconds;
    std::vector<std::pair<std::uint32_t, double>> tree_round_seconds;
    // The DFlash2 drafter's ring and features (ExecutorOptions::dflash2): every pass stores its
    // taps of the rows it computes; a sequence's kept rows go into its lane. spine_tap_after[li]:
    // the tap block li's output is (the next block's input); spine_final_tap: the final-normed
    // rows' tap; -1 where the drafter reads none.
    std::unique_ptr<dspine::Runtime> spine;
    std::vector<int> spine_tap_after;
    int spine_final_tap = -1;

    // A decode call of up to its columns() rows reads each block's weights into the L2 cache ahead
    // of the kernels that take them (models/weight_read_ahead.h). Null over several devices and on
    // a device whose cache admits no launch. reads_ahead: the pass under way does.
    std::unique_ptr<WeightReadAhead> ahead;
    bool reads_ahead = false;

    // Media (ExecutorOptions::image_cells, frame_cells): the tower shares the text arena.
    // One buffer holds a group's patches, then its rows. rows_owner identifies
    // the group that can still reuse these rows across prompt chunks.
    struct Media {
        std::vector<qwen3_5::VisionItem> items;
        std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads;
        std::size_t next = 0;
        std::optional<CudaEventTimer> timer;
        bool timed      = false;
        double prior_ms = 0;
    };
    struct RowsOwner {
        std::uint32_t sequence = ~0U;
        std::size_t item = 0, unit = 0;
    };
    std::unique_ptr<VisionTower> tower;
    DeviceBuffer media_io;
    std::size_t media_io_bytes = 0, vision_workspace_bytes = 0;
    std::uint32_t media_rows_capacity = 0;
    int video_pool = 1;
    std::size_t patch_features = 0;
    RowsOwner rows_owner;
    std::vector<Media> media;

    Impl(const Model& m, DeviceContext& d, ExecutorOptions o, std::size_t r = 0,
         RankTeam* t = nullptr)
        : model(m), device(d), options(o), config(m.config()), rank(r), team(t) {
        if (options.sequences == 0 || options.prefill_chunk == 0 || options.max_context == 0) {
            throw std::invalid_argument("muse_glimmer executor: invalid options");
        }
        if (team == nullptr ? device.size() != 1 || model.ranks() != 1
                            : model.ranks() != device.size() || rank >= device.size()) {
            throw std::invalid_argument("Muse Glimmer runs on one device, or with "
                                        "--tensor-parallel on every device it was loaded over");
        }
        if (options.max_context > config.max_position_embeddings) {
            throw std::invalid_argument("muse_glimmer executor: a context past the model's " +
                                        std::to_string(config.max_position_embeddings) +
                                        " positions");
        }
        static_assert(kMaxLookupDrafts + 1 <= kMaxLogitRows);
        if (options.draft_tokens > kMaxDrafts || options.lookup_tokens > kMaxLookupDrafts) {
            throw std::invalid_argument("muse_glimmer executor: at most " +
                                        std::to_string(kMaxDrafts) + " DFlash2 drafts or " +
                                        std::to_string(kMaxLookupDrafts) + " lookup drafts a round");
        }
        if (options.dflash2 && (!model.dflash2_config() || options.draft_tokens == 0 ||
                                options.draft_tokens + 1 > model.dflash2_config()->block_size)) {
            throw std::invalid_argument("muse_glimmer executor: DFlash2 drafting needs the "
                                        "artifact's drafter and 1 to its block less one drafts a "
                                        "round");
        }
        if (!options.dflash2 && options.draft_tokens != 0) {
            throw std::invalid_argument("muse_glimmer executor: drafts need the DFlash2 drafter");
        }
        if (options.draft_tree > 31) { throw std::invalid_argument("tree exceeds 31 nodes"); }
        verify_drafts = std::max({options.draft_tokens, options.lookup_tokens, options.draft_tree});
        stream    = team != nullptr ? device.rank(rank).stream : device.stream;
        device_id = device.rank(rank).device;
        // This rank's KV heads with their query heads, and its run of the MLP rows: every one of
        // them on one device.
        const TensorShare& share = model.share(rank);
        kv            = kv_format(options.kv_cache);
        // Longer sealed calls publish completed pages before speculative commit.
        if (kv.sealed() && options.lookup_tokens > 63) {
            throw std::invalid_argument("Muse Glimmer with sealed KV accepts at most 63 lookup drafts");
        }
        hidden        = int(config.hidden_size);
        kv_heads      = int(share.kv_head_end - share.kv_head_begin);
        query_heads   = kv_heads * int(config.num_attention_heads / config.num_key_value_heads);
        head_dim      = int(config.head_dim);
        vocab         = int(config.vocab_size);
        padded_vocab  = int(config.padded_vocab_size);
        window        = int(config.sliding_window);
        width         = int(share.mlp_end - share.mlp_begin);
        qkvg_rows     = 2 * (query_heads + kv_heads) * head_dim;
        // A team divides the pool's budget as it divides the KV heads, so its pages hold the
        // positions one device's would.
        page_budget = options.kv_page_budget_bytes / config.num_key_value_heads * std::uint64_t(kv_heads);
        if (team != nullptr) {
            attending = 0;
            for (std::size_t i = 0; i < model.ranks(); ++i) {
                attending += model.share(i).attends() ? 1 : 0;
            }
        }
        eps           = config.rms_norm_eps;
        post_eps      = config.post_norm_eps;
        q_scale       = config.qk_scale_factor;
        multiplier    = config.output_multiplier;
        cap           = config.final_logit_softcapping;
        options.prefill_chunk = std::min<std::uint32_t>(options.prefill_chunk, 4096);
        // A verification writes a round's drafts past the window before keeping only some: the
        // ring holds them without overwriting a key the window still needs, and kRewindSlack
        // positions more, which rewind() can take back (a banned word, a turn's tail).
        ring         = int(round_up(config.sliding_window + verify_drafts + kRewindSlack, 16));
        prefill_ring = int(round_up(config.sliding_window + options.prefill_chunk, 256));
        global_slots = int(round_up(options.max_context + 1, 256));
        positions.assign(options.sequences, 0);
        lora_keys.resize(options.sequences);
        if (const auto& edit = options.lora) {
            lora_vectors = DeviceBuffer(edit->vectors.size() * sizeof(float));
            lora_owners  = DeviceBuffer(edit->owners.size() * sizeof(std::uint32_t));
            lora_scales  = DeviceBuffer(options.sequences * edit->factors.size() * sizeof(float));
            lora_vectors.copy_from_host(edit->vectors.data(), lora_vectors.bytes);
            lora_owners.copy_from_host(edit->owners.data(), lora_owners.bytes);
            lora_scales.fill();
        }
        ring_floor.assign(options.sequences, 0);
        image_floors.assign(options.sequences);
        const RankWeights& rw = model.rank_weights(rank);
        {
            // Rows gathered, never multiplied: the stored matrix itself, without an input use.
            const Weight table = model.token_table(rw.token_embedding);
            const bool fractional = table.qtype == QType::FRACTIONAL_Q4_G256;
            const bool bf16       = table.qtype == QType::BF16;
            const bool nvfp4 = table.qtype == QType::NVFP4 && table.scales != nullptr &&
                               table.weight_scale_divisor > 0;
            const bool blocks = table.layout == QuantLayout::GgufBlocks || is_stq(table.qtype);
            if (table.n != padded_vocab || table.k != hidden ||
                !(fractional || bf16 || nvfp4 || blocks)) {
                throw std::invalid_argument("muse_glimmer: expected NVFP4, fractional Q4, BF16, STQ "
                                            "or GGUF table [" +
                                            std::to_string(padded_vocab) + ", " +
                                            std::to_string(hidden) + "]");
            }
            embedding.codes           = static_cast<const std::uint8_t*>(table.qdata);
            embedding.scales          = static_cast<const std::uint8_t*>(table.scales);
            embedding.rows            = table.n;
            embedding.k               = table.k;
            embedding.fractional = fractional;
            embedding.bf16            = bf16;
            if (nvfp4) { embedding.inverse_divisor = 1.0f / table.weight_scale_divisor; }
            if (blocks) {
                block_table  = table;
                table_scales = model.scaled_basis(rw.token_embedding, rank);
            }
        }
        final_norm = fp32(model, rw.final_norm, hidden);
        head_first = int(share.head_begin);
        head_rows  = int(share.head_end - share.head_begin);
        head_valid = std::clamp(vocab - head_first, 0, head_rows);
        if (head_rows > 0) {
            head = projection(model, {rw.output_head}, true);
            if (options.int4_int8) { route_int4_int8(head); }
            if (head.weight.n != head_rows || head.weight.k != hidden) {
                throw std::invalid_argument("muse_glimmer: the head must be [" +
                                            std::to_string(head_rows) + ", " +
                                            std::to_string(hidden) + "]");
            }
        }
        {
            // The rotation of the sliding-window blocks, as the reference computes it in FP32.
            std::vector<float> freq(head_dim / 2);
            for (std::size_t i = 0; i < freq.size(); ++i) {
                freq[i] = float(1.0 / std::pow(double(config.rope_theta),
                                               double(2 * i) / double(head_dim)));
            }
            inv_freq = DeviceBuffer(freq.size() * 4);
            inv_freq.copy_from_host(freq.data(), freq.size() * 4);
        }
        const int sequences       = int(options.sequences);
        const std::size_t row_f16 = std::size_t(head_dim) * sizeof(__half);
        if (kv.sealed() && kv_heads > 0) {
            sealed = models::SealedSequences(kv.storage, geometry(), sequences, global_slots);
        }
        {
            // The caches are sized up front for every sequence's whole context: refuse with the
            // numbers rather than fail inside an allocation. Counted here: what grows with the
            // context or the sequences; the reserve covers the rest of the workspace, the CUDA
            // graphs (some captured while serving) and a margin.
            std::size_t needed = 0;
            const std::size_t f16_row = 2 * row_f16, full_row = full_row_bytes();
            // A rank past the KV heads holds no cache.
            const bool pooled         = page_budget != 0 && kv_heads > 0;
            const std::size_t granule = pooled ? vmm::granularity(device_id) : 0;
            if (pooled && granule != 0) {
                needed += page_budget / granule * granule;
            }
            for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
                const std::size_t heads  = std::size_t(kv_heads) * std::size_t(sequences);
                const std::size_t copies = options.checkpoints ? 2 : 1;
                needed += config.full_attention[i]
                              ? (pooled ? 0 : std::size_t(global_slots) * full_row * heads)
                              : copies * std::size_t(ring) * f16_row * heads;
                if (config.full_attention[i] && kv.sealed() && kv_heads > 0) {
                    needed += copies * models::SealedSequences::edge_bytes(geometry()) *
                              std::size_t(sequences);
                }
            }
            needed += std::size_t(prefill_ring) * 2 * kv_heads * row_f16;
            if (!kv.sealed() && kv_heads > 0) {
                needed += std::size_t(options.prefill_chunk) * global_slots * 2;
            }
            if (kv.quantized()) { needed += std::size_t(global_slots) * kv_heads * f16_row; }
            needed += drafter_bytes();
            plan_vision();
            needed += media_io_bytes;
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            const std::size_t reserve = std::max(start_reserve(), vision_peak() + launch_reserve());
            if (needed + reserve > free_bytes) {
                throw InsufficientMemory(
                    "Muse Glimmer: the KV cache, checkpoints, prompt buffers and drafter state of " +
                    std::to_string(sequences) + " sequence(s) of " +
                    std::to_string(options.max_context) + " tokens need " +
                    std::to_string(needed >> 20) + " MiB beside " + std::to_string(reserve >> 20) +
                    " MiB for the workspace and CUDA graphs, and " +
                    std::to_string(free_bytes >> 20) +
                    " MiB are free after the weights; lower --max-concurrency, --max-context or "
                    "--kv-page-budget");
            }
            if (pooled) {
                pages = std::make_unique<KvPagePool>(page_budget, device_id,
                                                     options.sequences, 256);
            }
        }
        const auto* ablation        = model.ablation() ? &*model.ablation() : nullptr;
        const auto* ablation_config = model.ablation_config() ? &*model.ablation_config() : nullptr;
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            const LayerWeights& lw = rw.layers[i];
            LayerPlan p;
            p.full = config.full_attention[i];
            if (kv_heads > 0) {
                p.qkvg   = joint_projection(model, {lw.query, lw.key, lw.value, lw.gate});
                p.output = projection(model, {lw.output});
            }
            p.gate_up = joint_projection(model, {lw.mlp_gate, lw.mlp_up}, !options.nvfp4_a4);
            p.down    = projection(model, {lw.mlp_down}, !options.nvfp4_a4);
            if (options.draft_gemv_order &&
                (!options.dflash2 || options.sequences != 1 || model.ranks() != 1 ||
                 options.nvfp4_int8 || kv.quantized() || kv.sealed() ||
                 head.weight.qtype != QType::NVFP4 || !p.qkvg.nvfp4() ||
                 p.output.weight.qtype != QType::NVFP4 || !p.gate_up.nvfp4() ||
                 p.down.weight.qtype != QType::NVFP4)) {
                throw std::invalid_argument(
                    "--draft-gemv-order requires Muse DFlash2 with NVFP4 target weights, "
                    "one GPU, one slot, unsealed F16 KV and W4A16 decode");
            }
            if (options.nvfp4_int8) {
                if (kv_heads > 0) {
                    for (auto& part : p.qkvg.parts) { route_nvfp4_int8(part); }
                    route_nvfp4_int8(p.output);
                }
                for (auto& part : p.gate_up.parts) { route_nvfp4_int8(part); }
                route_nvfp4_int8(p.down);
            }
            if (options.int4_int8) {
                if (kv_heads > 0) {
                    for (auto& part : p.qkvg.parts) { route_int4_int8(part); }
                    route_int4_int8(p.output);
                }
                for (auto& part : p.gate_up.parts) { route_int4_int8(part); }
                route_int4_int8(p.down);
            }
            if ((kv_heads > 0 && (p.qkvg.rows != qkvg_rows || p.output.weight.n != hidden)) ||
                p.gate_up.rows != 2 * width || p.down.weight.n != hidden) {
                throw std::invalid_argument("muse_glimmer: block " + std::to_string(i) +
                                            "'s projections do not have the config's shapes");
            }
            p.input_norm          = fp32(model, lw.input_norm, hidden);
            p.post_attention_norm = fp32(model, lw.post_attention_norm, hidden);
            p.ffn_norm            = fp32(model, lw.ffn_norm, hidden);
            p.post_ffn_norm       = fp32(model, lw.post_ffn_norm, hidden);
            if (const auto& edit = options.lora) {
                const auto directions = [&](Lora::Site site) {
                    kernels::TailDirections args;
                    args.vectors  = static_cast<const float*>(lora_vectors.p) +
                                    std::size_t(site.first) * hidden;
                    args.owners   = static_cast<const std::uint32_t*>(lora_owners.p) + site.first;
                    args.scales   = static_cast<const float*>(lora_scales.p);
                    args.count    = int(site.count);
                    args.adapters = int(edit->factors.size());
                    return args;
                };
                p.attention_lora = directions(edit->layers[i][0]);
                p.mlp_lora       = directions(edit->layers[i][1]);
            }
            if (ablation != nullptr) {
                p.attention_strength = ablation_config->attention_strength[i];
                p.mlp_strength       = ablation_config->mlp_strength[i];
                if (p.attention_strength != 0.0f) {
                    p.attention_direction = fp32(model, rw.attention_ablation->at(i), hidden);
                }
                if (p.mlp_strength != 0.0f) {
                    p.mlp_direction = fp32(model, rw.mlp_ablation->at(i), hidden);
                }
            }
            p.slots       = p.full ? global_slots : ring;
            p.ring        = p.full ? 0 : ring;
            p.head_stride = std::int64_t(p.slots) * head_dim;
            p.seq_stride  = p.head_stride * kv_heads;
            if (kv_heads == 0) {
                // A rank past the KV heads: no cache, no checkpoint.
            } else if (p.full && kv.quantized()) {
                // A row per (sequence, KV head) in each of the four areas, as the F16 caches.
                const auto plane = [&](KvArea& codes, KvArea& scales, KvCoding coding,
                                       bool rotated) {
                    const std::size_t code = kv_code_bytes(coding), scale = kv_scale_bytes(coding);
                    codes  = KvArea(std::size_t(sequences), kv_heads, std::size_t(p.slots) * code,
                                    code, pages.get());
                    scales = KvArea(std::size_t(sequences), kv_heads,
                                    std::size_t(p.slots) * scale, scale, pages.get());
                    kv_bytes += codes.fixed_bytes() + scales.fixed_bytes();
                    KvPlaneView view;
                    view.codes      = static_cast<std::uint8_t*>(codes.p);
                    view.scales     = static_cast<std::uint8_t*>(scales.p);
                    view.code_row   = std::int64_t(code);
                    view.scale_row  = std::int64_t(scale);
                    view.code_head  = std::int64_t(codes.row_bytes);
                    view.scale_head = std::int64_t(scales.row_bytes);
                    view.code_seq   = view.code_head * kv_heads;
                    view.scale_seq  = view.scale_head * kv_heads;
                    view.coding     = coding;
                    view.rotated    = rotated;
                    return view;
                };
                p.k_plane = plane(p.k_codes, p.k_scales, kv.key, kv.rotated_keys);
                p.v_plane = plane(p.v_codes, p.v_scales, kv.value, false);
            } else if (p.full && kv.sealed()) {
                for (const bool values : {false, true}) {
                    KvArea& area = values ? p.v_codes : p.k_codes;
                    area         = KvArea(std::size_t(sequences), 1, sealed.sequence_bytes(values),
                                          sealed.position_bytes(values), pages.get());
                    kv_bytes += area.fixed_bytes();
                }
                p.edges = DeviceBuffer(sealed.edge_bytes() * std::size_t(sequences));
                p.edges.fill(0);
                kv_bytes += p.edges.bytes;
            } else {
                for (KvArea* area : {&p.k, &p.v}) {
                    *area = KvArea(std::size_t(sequences), kv_heads,
                                   std::size_t(p.head_stride) * sizeof(__half), row_f16,
                                   p.full ? pages.get() : nullptr);
                    kv_bytes += area->fixed_bytes();
                }
            }
            if (options.checkpoints && kv_heads > 0) {
                // Sized up front with the cache, so a configuration that cannot hold them is
                // refused at startup instead of failing a request's first checkpoint.
                for (const auto& rings : ring_buffers(p, 0)) {
                    p.checkpoint.emplace_back(rings.second * std::size_t(sequences));
                    kv_bytes += p.checkpoint.back().bytes;
                }
            }
            layers.push_back(std::move(p));
        }
        if (pages) {
            // Each sequence's rows of every full block's areas, now that they hold their places.
            for (LayerPlan& p : layers) {
                for (const KvArea* a : full_areas(p)) {
                    auto& area = const_cast<KvArea&>(*a);
                    for (std::uint32_t o = 0; o < options.sequences; ++o) {
                        pages->add(o, area.region, std::size_t(o) * area.rows * area.row_bytes,
                                   std::uint32_t(area.rows), area.row_bytes, area.position_bytes,
                                   std::uint32_t(area.row_bytes / area.position_bytes));
                    }
                }
            }
            pages->require_sequence("Muse Glimmer");
            kv_bytes += std::uint64_t(pages->pages()) * pages->page_bytes();
        }
        if (kv_heads > 0) {
            const std::size_t staging = std::size_t(prefill_ring) * kv_heads * row_f16;
            staging_k = DeviceBuffer(staging);
            staging_v = DeviceBuffer(staging);
            staging_k.fill(0);
            staging_v.fill(0);
            kv_bytes += 2 * staging;
            if (!kv.sealed()) {
                mask_full = KvArea(1, 1, std::size_t(options.prefill_chunk) * global_slots * 2,
                                   std::size_t(options.prefill_chunk) * 2);
            }
            if (kv.quantized()) {
                const std::size_t half_bytes =
                    round_up(std::size_t(kv_heads) * std::size_t(global_slots) * row_f16, kAlign);
                full_stage_kv = DeviceBuffer(2 * half_bytes);
                full_stage_kv.fill(0);
                full_stage_k.p = full_stage_kv.p;
                full_stage_k.bytes = half_bytes;
                full_stage_v.p = static_cast<std::byte*>(full_stage_kv.p) + half_bytes;
                full_stage_v.bytes = half_bytes;
            }
        }
        {
            std::vector<std::int32_t> identity(decode_rows());
            std::iota(identity.begin(), identity.end(), 0);
            d_identity = DeviceBuffer(identity.size() * 4);
            d_identity.copy_from_host(identity.data(), identity.size() * 4);
            if (kv.sealed()) {
                std::vector<std::int32_t> slots(
                    staging_rows());
                for (std::size_t i = 0; i < slots.size(); ++i) {
                    slots[i] = std::int32_t(i) * kv_heads;
                }
                d_row_slots = DeviceBuffer(slots.size() * 4);
                d_row_slots.copy_from_host(slots.data(), slots.size() * 4);
            }
        }
        const int sms =
            team != nullptr ? device.rank(rank).multiprocessor_count() : device.multiprocessor_count();
        // Upper bounds: a step uses as many as its keys fill (a tile of 16 each), so the sliding
        // window's 2049 keys take 16 splits of eight tiles and a long full-attention context fills
        // a wave of the kernel.
        decode_splits_full    = std::clamp(2 * sms / std::max(1, kv_heads), 1, 128);
        decode_splits_sliding = 16;
        // Both KV heads on one device: pairs, unless the card's profile keeps single rows.
        if (team == nullptr && kv.key == KvCoding::Int8G64 && kv.value == KvCoding::Int8G64) {
            for (const int rows : {8, 16}) {
                paired_rows[rows / 16] =
                    ops::device_route_schedule("muse_paired_rows/int8", rows) != "single";
            }
        }
        const std::size_t rows = staging_rows();
        d_tokens    = DeviceBuffer(rows * 4);
        d_positions = DeviceBuffer(rows * 4);
        d_sequences = DeviceBuffer(rows * 4);
        if (options.lora) { d_sequences.fill(); }
        d_slots     = DeviceBuffer(rows * 4);
        d_starts    = DeviceBuffer(rows * 4);
        h_staging   = std::make_unique<PinnedHostBuffer>(kStagingRegions * rows * 4);
        staged      = team != nullptr ? std::make_unique<CudaCompletionEvent>(device.rank(rank))
                                      : std::make_unique<CudaCompletionEvent>(device);
        if (root()) { logits_bf16 = DeviceBuffer(std::size_t(vocab) * kMaxLogitRows * 2); }
        int8_prompts    = std::any_of(layers.begin(), layers.end(), [&](const LayerPlan& p) {
            const int t = int(options.prefill_chunk);
            return int8_bytes(p.gate_up, t) != 0 || int8_bytes(p.down, t) != 0 ||
                   (kv_heads > 0 &&
                    (int8_bytes(p.output, t) != 0 ||
                     (options.fast_prefill_attention && int8_bytes(p.qkvg, t) != 0)));
        });
        workspace_bytes = std::max(plan_workspace(), vision_peak());
        {
            // What the workspace leaves room for: the drafter's state and the media rows, allocated
            // after it, and the CUDA graphs and kernels.
            const std::size_t beside = drafter_bytes() + (receives_media ? media_io_bytes : 0) +
                                       launch_reserve() + stream_plan_bytes();
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            if (cublas_slabs && workspace_bytes + beside > free_bytes) {
                cublas_slabs    = false;
                workspace_bytes = std::max(plan_workspace(), vision_peak());
            }
            if (workspace_bytes + beside > free_bytes) {
                throw InsufficientMemory(
                    "Muse Glimmer: the workspace of " + std::to_string(workspace_bytes >> 20) +
                    " MiB and " + std::to_string(beside >> 20) +
                    " MiB for the drafter's state, media rows, CUDA graphs and kernel loading need "
                    "more than the " +
                    std::to_string(free_bytes >> 20) +
                    " MiB free after the caches; lower --max-concurrency, --max-context or "
                    "--prefill-chunk");
            }
        }
        workspace = std::make_unique<WorkspaceArena>(workspace_bytes);
        plan_routes();
        gguf_text_blocks = !layers.empty() && (is_gguf(layers.front().down.weight.qtype) ||
                                               is_stq(layers.front().down.weight.qtype));
        plan_streaming();
        log_placement();
        if (drafter() != nullptr) { make_spine(); }
        plan_free_vram_fill();
        plan_idle_matrices();
        plan_head_alias();
        if (team == nullptr) {
            ahead = std::make_unique<WeightReadAhead>();
            if (!ahead->active()) { ahead.reset(); }
        }
        if (receives_media) { media_io = DeviceBuffer(media_io_bytes); }
        if (tower) {
            for (Media& m : media) { m.timer.emplace(device, stream); }
        }
    }

    ~Impl() {
        ninfer::wait_for_stream(stream);
        if (pages != nullptr) { pages->set_recall({}); }
        if (std::getenv("NINFER_HOST_ROWS_STATS") != nullptr) { log_routes(); }
        if (copy_stream != nullptr) {
            ninfer::wait_for_stream(copy_stream);
            for (StreamUnit& u : stream_units) {
                cudaEventDestroy(u.landed);
                cudaEventDestroy(u.done);
            }
            cudaEventDestroy(ring_idle);
            cudaStreamDestroy(copy_stream);
        }
    }

    // ---- Media ------------------------------------------------------------------------------------

    // The vision tower and its buffers' sizes, when the model holds it and the options admit media:
    // the patches of the largest image (image_cells rows of 2 x 2 patches) or video group
    // (frame_cells rows of 2 x 2 pooled 2 x 2 patches), and its rows.
    void plan_vision() {
        media.resize(options.sequences);
        if (!model.vision() || (options.image_cells == 0 && options.frame_cells == 0)) { return; }
        const VisionConfig& vc = *model.vision_config();
        video_pool = int(std::lround(std::sqrt(double(vc.video_compression_ratio))));
        if (video_pool < 1 || std::uint32_t(video_pool * video_pool) != vc.video_compression_ratio ||
            vc.text_hidden_size != std::uint32_t(hidden)) {
            throw std::invalid_argument("muse_glimmer: the vision tower's video pooling or width "
                                        "does not match the implemented geometry");
        }
        const std::uint32_t cell = vc.merge_size * vc.merge_size;
        const std::uint32_t patches =
            std::max(options.image_cells * cell,
                     options.frame_cells * cell * std::uint32_t(video_pool * video_pool));
        media_rows_capacity = std::max(options.image_cells, options.frame_cells);
        patch_features = std::size_t(3) * vc.patch_temporal * vc.patch_size * vc.patch_size;
        media_io_bytes =
            round_up(std::size_t(media_rows_capacity) * std::size_t(hidden) * 2, kAlign);
        receives_media    = true;
        media_max_patches = patches;
        // Rank 0 encodes; the other ranks take its rows (unit_rows()).
        if (!root()) { return; }
        tower = std::make_unique<VisionTower>(model, patches, options.nvfp4_a4,
                                              options.nvfp4_int8);
        media_max_patches      = tower->max_patches();
        vision_workspace_bytes = round_up(tower->workspace_bytes(), kAlign);
        media_io_bytes =
            std::max(media_io_bytes, round_up(std::size_t(patches) * patch_features * 2, kAlign));
    }

    // pass() has allocated only its FP32 residual when it places media. encode()
    // releases its scratch before the prompt masks and transformer blocks use the arena.
    [[nodiscard]] std::size_t vision_peak() const {
        if (!tower) { return 0; }
        return round_up(std::size_t(options.prefill_chunk) * hidden * 4, kAlign) +
               vision_workspace_bytes;
    }

    void set_media(std::uint32_t s, const qwen3_5::PreparedPromptData& prompt) {
        Media& m = media.at(s);
        if (!prompt.vision_items.empty() && !receives_media) {
            throw std::invalid_argument("Muse Glimmer: this engine runs without its vision tower; "
                                        "start it with --vision to read images and video");
        }
        if (prompt.media_payloads.size() < prompt.vision_items.size()) {
            throw std::invalid_argument("Muse Glimmer: a media item without its patches");
        }
        m.items    = prompt.vision_items;
        m.payloads = prompt.media_payloads;
        m.next     = 0;
        m.timed    = false;
        m.prior_ms = 0;
        if (rows_owner.sequence == s) { rows_owner = {}; }
    }

    void clear_media(std::uint32_t s) {
        Media& m = media.at(s);
        m.items.clear();
        m.payloads.clear();
        m.next = 0;
        if (rows_owner.sequence == s) { rows_owner = {}; }
    }

    [[nodiscard]] double vision_seconds(std::uint32_t s) const {
        const Media& m = media.at(s);
        if (!m.timed) { return 0.0; }
        return (m.prior_ms + m.timer->elapsed_ms()) / 1000.0;
    }

    // Unit `u` of the sequence's item `index` (an image, or a video's pair of frames u) encoded
    // into media_io: from the cache of encoded media when it holds them, else by the tower, and
    // then kept there. Rank 0 encodes; every other rank takes the rows from it.
    const __nv_bfloat16* unit_rows(std::uint32_t s, std::size_t index, std::size_t u) {
        auto* out = static_cast<__nv_bfloat16*>(media_io.p);
        if (rows_owner.sequence == s && rows_owner.item == index && rows_owner.unit == u) {
            return out;
        }
        const Media& m                               = media[s];
        const qwen3_5::VisionItem& item              = m.items[index];
        const qwen3_5::PreparedMediaPayload& payload = *m.payloads.at(index);
        const bool video  = item.modality == qwen3_5::PromptModality::Video;
        const int gh      = item.grid.height, gw = item.grid.width;
        const int pool    = video ? video_pool : 1;
        const std::size_t units = video ? std::size_t(std::max(item.grid.temporal, 0)) : 1;
        const std::size_t unit_values = std::size_t(std::max(gh, 0)) * std::size_t(std::max(gw, 0)) *
                                        patch_features;
        const auto data = payload.span();
        if (gh <= 0 || gw <= 0 || gh % (2 * pool) != 0 || gw % (2 * pool) != 0 ||
            item.token_spans.size() != units || u >= units ||
            std::size_t(gh) * std::size_t(gw) > media_max_patches ||
            item.token_spans[u].count != VisionTower::rows(gh, gw, pool) ||
            VisionTower::rows(gh, gw, pool) > media_rows_capacity ||
            data.size() != units * unit_values) {
            throw std::invalid_argument("Muse Glimmer: invalid media item");
        }
        const std::uint32_t rows   = VisionTower::rows(gh, gw, pool);
        const std::size_t elements = std::size_t(rows) * std::size_t(hidden);
        rows_owner                 = {};
        if (root()) {
            const auto& cache = options.embeddings;
            const auto key = cache.key(item, payload, u * unit_values, rows, std::uint64_t(hidden));
            const bool keyed = cache.cache != nullptr && key.elements() == elements;
            const auto hit   = keyed ? cache.cache->lookup(key) : decltype(cache.cache->lookup(key)){};
            if (hit && hit.elements == elements) {
                CUDA_CHECK(cudaMemcpyAsync(out, hit.span().data(), hit.span().size_bytes(),
                                           cudaMemcpyHostToDevice, stream));
                // The lease keeps the cached rows until the copy has read them.
                CUDA_CHECK(ninfer::wait_for_stream(stream));
            } else {
                // A pageable source: the call returns once its bytes are staged.
                CUDA_CHECK(cudaMemcpyAsync(media_io.p, data.data() + u * unit_values,
                                           unit_values * 2, cudaMemcpyHostToDevice, stream));
                tower->encode(out, gh, gw, pool, out, *workspace, stream);
                if (keyed) {
                    (void)cache.cache->capture(key, [&](std::span<std::uint16_t> output) {
                        CUDA_CHECK(cudaMemcpyAsync(output.data(), out, output.size_bytes(),
                                                   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                    });
                }
            }
        }
        if (team != nullptr) { team->broadcast(rank, out, elements * sizeof(__nv_bfloat16)); }
        rows_owner = {s, index, u};
        return out;
    }

    // The media rows of the sequence's positions [from, from + n) in place of their embeddings in
    // h (FP32 [n][hidden]); items wholly before them are in the sequence's state.
    void inject(std::uint32_t s, std::uint32_t from_position, int n, float* h) {
        Media& m = media[s];
        const std::size_t from = from_position, until = from + std::size_t(n);
        bool started = false;
        while (m.next < m.items.size()) {
            const qwen3_5::VisionItem& item = m.items[m.next];
            if (item.token_spans.empty() || item.token_spans.front().begin >= until) { break; }
            for (std::size_t u = 0; u < item.token_spans.size(); ++u) {
                const qwen3_5::TokenSpan span = item.token_spans[u];
                const std::size_t start = std::max(from, span.begin);
                const std::size_t end   = std::min(until, span.begin + span.count);
                if (start >= end) { continue; }
                if (!started && m.timer) {
                    // One event pair per sequence: read it before it times another stretch.
                    if (m.timed) {
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                        m.prior_ms += m.timer->elapsed_ms();
                    }
                    m.timer->start();
                }
                started = true;
                const __nv_bfloat16* rows = unit_rows(s, m.next, u);
                vision_kernels::overlay(h + (start - from) * std::size_t(hidden),
                                        rows + (start - span.begin) * std::size_t(hidden),
                                        int(end - start), hidden, stream);
            }
            const qwen3_5::TokenSpan last = item.token_spans.back();
            if (last.begin + last.count > until) { break; }
            m.payloads[m.next].reset();
            if (rows_owner.sequence == s && rows_owner.item == m.next) { rows_owner = {}; }
            ++m.next;
        }
        if (started && m.timer) {
            m.timer->record_stop();
            m.timed = true;
        }
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    // ---- Drafter ----------------------------------------------------------------------------------

    // The drafter's state: a lane per sequence and one per checkpoint; a prompt chunk's kept rows
    // (the last window of them; with several sequences, every row of a pass of their pieces) or a
    // decode or verification call's rows of taps; and proposals for up to eight sequences at once,
    // which a decode step of more rows commits eight at a time.
    // What this rank runs of the drafter (none: nothing).
    [[nodiscard]] const RankDrafter* drafter() const {
        return options.dflash2 ? model.drafter(rank) : nullptr;
    }
    [[nodiscard]] dspine::RuntimeOptions spine_options() const {
        const std::uint32_t ring_window = model.dflash2_config()->sliding_window;
        dspine::RuntimeOptions o;
        o.sequences       = options.sequences;
        o.kept_states     = options.checkpoints ? 1 : 0;
        o.max_context     = options.max_context;
        o.draft_tokens    = options.draft_tokens;
        o.tree            = options.draft_tree;
        o.draft_rows      = std::min(options.sequences, kSpineRows);
        o.commit_rows     = std::min(options.sequences, kSpineRows);
        o.feature_columns = std::max<std::uint32_t>(
            options.sequences > 1 ? options.prefill_chunk
                                  : std::min(options.prefill_chunk, ring_window),
            std::uint32_t(decode_rows()));
        const auto columns = static_cast<std::int32_t>(o.draft_tokens * o.draft_rows);
        o.head_bytes       = linear_bytes(head, std::max(columns, 1));
        o.head_rows        = model.head_divided() ? std::uint32_t(head_rows) : 0;
        o.cuda_graphs = options.cuda_graphs;
        return o;
    }

    // The drafter reads the target's token rows as the table holds them (before the embedding's
    // norm, as the release's drafter embeds them) and its head's logits linear in the hidden rows,
    // the head's own products without output_multiplier or the soft cap: the selector adds its
    // path terms to them at that scale. Its vocabulary is the head's scored rows: the padding rows
    // past them are zero, and no token of a sequence reaches them.
    void make_spine() {
        dspine::Target target;
        target.hidden = std::uint32_t(hidden);
        target.vocab  = std::uint32_t(vocab);
        target.layers = config.num_hidden_layers;
        target.domain = static_cast<std::int32_t>(model.resources().public_token_count);
        target.logits = DType::FP32;
        target.embed  = [this](const Tensor& ids, Tensor& rows, cudaStream_t on) {
            const auto* tokens = static_cast<const std::int32_t*>(ids.data);
            auto* raw          = static_cast<__nv_bfloat16*>(rows.data);
            if (table_scales.input) {
                ops::detail::scaled_embed(*block_table, table_scales, tokens, ids.ne[0], nullptr,
                                          raw, on);
            } else if (block_table) {
                ops::detail::table_rows(*block_table, tokens, ids.ne[0], raw, hidden, on);
            } else {
                kernels::embed(embedding, tokens, ids.ne[0], eps, nullptr, raw, on);
            }
        };
        target.head = [this](const Tensor& x, Tensor& logits, WorkspaceArena& work,
                             cudaStream_t on) {
            // Select directly from the padded head. The public domain excludes every pad row.
            draft_head(x, logits, work, on);
        };
        const RankDrafter& own = *drafter();
        spine = std::make_unique<dspine::Runtime>(own.config, own.operands, std::move(target),
                                                  spine_options(), drafter_share());
        // Target layer v is block v's input, the output of the block before it; the last one,
        // num_hidden_layers, the final norm's rows.
        spine_tap_after.assign(layers.size(), -1);
        for (std::size_t v = 1; v < layers.size(); ++v) {
            spine_tap_after[v - 1] = spine->tap_of(std::uint32_t(v));
        }
        spine_final_tap = spine->tap_of(std::uint32_t(layers.size()));
        tap_window      = std::int64_t(spine->window());
        final_tap       = spine_final_tap >= 0;
        if (spine->tap_of(0) >= 0) {
            throw std::invalid_argument("muse_glimmer DFlash2: a tap of the token rows");
        }
    }

    // This rank's part of a drafter the ranks divide (none: one rank runs it whole). The branches'
    // partials cross as the blocks' do, and rank 0 chains the drafts from the candidates of every
    // rank's rows of the head.
    [[nodiscard]] dflash2::Share drafter_share() {
        dflash2::Share share;
        if (!model.head_divided()) { return share; }
        share.selects = root();
        share.partial = [this] { return team->partial(rank); };
        share.sum     = [this](Tensor& out, cudaStream_t) {
            team->exchange(rank, static_cast<__nv_bfloat16*>(out.data),
                           std::int64_t(out.ne[0]) * out.ne[1], team->ranks());
        };
        share.replay = [this](std::uint32_t key, const std::function<void()>& work) {
            run_graph(kDraftKey + key, work);
        };
        share.candidates = [this](const Tensor& x, Tensor& ids, Tensor& scores,
                                  WorkspaceArena& work, cudaStream_t on) {
            // The public domain excludes every pad row.
            const auto domain          = std::int32_t(model.resources().public_token_count);
            const std::int32_t columns = x.ne[1];
            const std::size_t bytes    = std::size_t(columns) * 16 * sizeof(std::int64_t);
            const auto ranks           = std::int32_t(team->ranks());
            Tensor lists               = work.alloc(DType::I64, {16, columns, root() ? ranks : 1});
            {
                auto scope    = work.scope();
                Tensor logits = work.alloc(DType::FP32, {head_rows, columns});
                draft_head(x, logits, work, on);
                Tensor own(lists.data, DType::I64, {16, columns});
                ops::candidate_topk_shard(logits, head_first,
                                          std::clamp(domain - head_first, 0, head_rows), own, work,
                                          on);
            }
            std::vector<void*> into(team->ranks());
            for (std::size_t r = 1; root() && r < into.size(); ++r) {
                into[r] = static_cast<std::uint8_t*>(lists.data) + r * bytes;
            }
            team->gather(rank, lists.data, root() ? 0 : bytes, into);
            if (root()) { ops::candidate_topk_merge(lists, ids, scores, on); }
        };
        return share;
    }

    // Tap `tap` of the drafter (none when negative): rows [first, first + n) of FP32 rows [T][H]
    // into feature columns [0, n).
    void store_tap(int tap, const float* rows, int first, int n) {
        if (!spine || tap < 0 || n <= 0) { return; }
        spine->store_tap(std::uint32_t(tap),
                         Tensor(const_cast<float*>(rows) + std::int64_t(first) * hidden,
                                DType::FP32, {hidden, n}),
                         0, stream);
    }

    // ---- Sizes ------------------------------------------------------------------------------------

    // The state that make_spine() allocates.
    [[nodiscard]] std::size_t drafter_bytes() const {
        const RankDrafter* own = drafter();
        return own == nullptr ? 0
                              : dspine::Runtime::planned_bytes(own->config, own->operands,
                                                               DType::FP32, spine_options());
    }

    // The startup check's room for the workspace and the CUDA graphs: 1.5 GiB at the full
    // 2048-token chunk; a narrower chunk keeps 512 MiB and then checks the planned workspace with
    // launch_reserve() beside it.
    static constexpr std::uint32_t kFullChunk   = 2048;
    static constexpr std::size_t kGraphReserve  = std::size_t(320) << 20;
    static constexpr std::size_t kKernelReserve = std::size_t(256) << 20;
    [[nodiscard]] std::size_t launch_reserve() const {
        if (const char* v = std::getenv("NINFER_LAUNCH_RESERVE_MIB")) {
            return std::size_t(std::max(64, std::atoi(v))) << 20;
        }
        return options.cuda_graphs ? kGraphReserve : kKernelReserve;
    }
    [[nodiscard]] std::size_t start_reserve() const {
        return options.prefill_chunk >= kFullChunk ? std::size_t(1536) << 20
                                                   : std::size_t(512) << 20;
    }

    // Bytes of one (sequence, KV head)'s position in a full block: K and V.
    [[nodiscard]] std::size_t full_row_bytes() const {
        if (kv.sealed()) {
            return (models::SealedSequences::position_bytes(kv.storage, geometry(), false) +
                    models::SealedSequences::position_bytes(kv.storage, geometry(), true)) /
                   std::size_t(kv_heads);
        }
        if (!kv.quantized()) { return 2 * std::size_t(head_dim) * sizeof(__half); }
        return std::size_t(kv_code_bytes(kv.key) + kv_scale_bytes(kv.key) +
                           kv_code_bytes(kv.value) + kv_scale_bytes(kv.value));
    }

    [[nodiscard]] ops::AttentionHeadGeometry geometry() const {
        return {.head_dim = head_dim, .query_heads = query_heads, .kv_heads = kv_heads};
    }

    // A full block's areas, by position: the F16 caches, the quantized planes or the sealed pages;
    // none for a sliding block.
    [[nodiscard]] std::vector<const KvArea*> full_areas(const LayerPlan& p) const {
        if (!p.full || kv_heads == 0) { return {}; }
        if (kv.sealed()) { return {&p.k_codes, &p.v_codes}; }
        if (!kv.quantized()) { return {&p.k, &p.v}; }
        return {&p.k_codes, &p.k_scales, &p.v_codes, &p.v_scales};
    }

    static constexpr std::size_t kStagingRegions = 5;
    static constexpr int kMlpRows  = 512; // tokens per FP32 [gate; up] plane

    // Rows of a decode or verification call: a decode step of every sequence (up to
    // ops::kMaximumDecodeRows), a verification of one sequence's anchor and drafts, or of several
    // sequences' anchors and the drafts a shared round leaves each.
    [[nodiscard]] int decode_rows() const {
        return std::max<int>({int(options.sequences), int(verify_drafts) + 1,
                              verify_drafts > 0 ? 2 * std::min<int>(int(options.sequences), 3) : 1,
                              int(options.shared_rows)});
    }

    // Rows the staging buffers hold: a prompt chunk's tokens or a decode call's rows.
    [[nodiscard]] std::size_t staging_rows() const {
        return std::max<std::size_t>(options.prefill_chunk, std::size_t(decode_rows()));
    }

    [[nodiscard]] std::size_t linear_bytes(const ops::SingleProjectionWeight& w,
                                           int columns) const {
        if (w.scaled_hadamard.input) {
            return ops::detail::scaled_project_bytes(w.weight, columns);
        }
        // Without its BF16 rows an A16 product of these shapes takes no workspace.
        if (takes_exact_cublas(w, 1, columns) && !exact_rows(w, 1, columns)) { return 0; }
        return ops::linear_workspace_capacity_bytes(w.weight.qtype, w.weight.n, w.weight.k,
                                                    w.policy, 1, std::max(columns, 1));
    }

    [[nodiscard]] std::size_t linear_bytes(const JointProjection& w, int columns) const {
        if (w.parts.size() == 1) { return linear_bytes(w.parts.front(), columns); }
        if (w.parts.front().scaled_hadamard.input) {
            std::size_t bytes = 0;
            for (const auto& part : w.parts) {
                bytes = std::max(bytes, linear_bytes(part, columns));
            }
            return bytes;
        }
        std::vector<ops::detail::GgufShape> shapes;
        std::size_t bytes = 0;
        for (const auto& part : w.parts) {
            if (ops::detail::block_product_format(part.weight.qtype)) {
                shapes.push_back({part.weight.qtype, part.weight.n, part.weight.k});
            } else {
                bytes = std::max(bytes, round_up(std::size_t(part.weight.n) * columns * 4, kAlign) +
                                            std::max(linear_bytes(part, columns),
                                                     int8_core_bytes(part, columns)));
            }
        }
        return std::max(bytes, ops::detail::gguf_project_workspace_bytes(shapes, 1,
                                                                         std::max(columns, 1)));
    }

    // A block projection's policy in a pass that takes fast_prefill_int8_cores.
    [[nodiscard]] static ops::LinearPolicy int8_core_policy(const ops::SingleProjectionWeight& w) {
        return takes_nvfp4_int8(w) ? ops::LinearPolicy::AllowNvfp4Int8 : w.policy;
    }

    // Its workspace in a pass of `columns` rows on that route.
    [[nodiscard]] static std::size_t int8_core_bytes(const ops::SingleProjectionWeight& w,
                                                     int columns) {
        if (w.scaled_hadamard.input) {
            return ops::detail::scaled_project_bytes(w.weight, columns);
        }
        return ops::linear_workspace_capacity_bytes(w.weight.qtype, w.weight.n, w.weight.k,
                                                    int8_core_policy(w), 1, std::max(columns, 1));
    }

    [[nodiscard]] std::size_t int8_core_bytes(const JointProjection& w, int columns) const {
        return w.parts.size() == 1 ? int8_core_bytes(w.parts.front(), columns)
                                   : linear_bytes(w, columns);
    }

    // Whether a prompt pass of some first..last rows multiplies block matrix w in its int8 form.
    [[nodiscard]] bool takes_int8(const ops::SingleProjectionWeight& w, int first, int last) const {
        return options.fast_prefill && ops::detail::nvfp4_cublas_supported(w.weight) &&
               ops::detail::nvfp4_cublas_int8_takes(w.weight.n, w.weight.k, first, last);
    }

    // That form's bytes in a pass of up to t rows.
    [[nodiscard]] std::size_t int8_bytes(const ops::SingleProjectionWeight& w, int t) const {
        return takes_int8(w, 1, t) ? ops::detail::nvfp4_cublas_matrix_bytes(w.weight.n, w.weight.k)
                                   : 0;
    }

    [[nodiscard]] std::size_t int8_bytes(const JointProjection& w, int t) const {
        return w.parts.size() == 1 ? int8_bytes(w.parts.front(), t) : 0;
    }

    std::size_t plan_workspace(std::size_t prompt = 0) const {
        // Every row-proportional buffer at the widest call: a prompt chunk or a decode call.
        const std::size_t t = std::max<std::size_t>(prompt ? prompt : options.prefill_chunk,
                                                    decode_rows());
        const std::size_t h        = hidden;
        const std::size_t q_floats = std::size_t(query_heads) * head_dim;
        const std::size_t mlp_rows = std::min<std::size_t>(t, kMlpRows);
        std::size_t bytes          = 0;
        const auto add             = [&](std::size_t n) { bytes += round_up(n, kAlign); };
        add(t * h * 4);                         // residual
        add(t * h * 2);                         // normalized input
        add(t * h * 2);                         // MLP input
        // The drafter is constructed after this plan. Only a tap at the
        // final norm needs an extra FP32 plane. Earlier taps read the residual.
        if (drafter() != nullptr) {
            const auto& taps = model.dflash2_config()->target_layer_ids;
            if (std::find(taps.begin(), taps.end(), layers.size()) != taps.end()) {
                add(t * h * 4);
            }
        }
        add(t * std::size_t(qkvg_rows) * 4);    // [Q; K; V; gate] FP32
        add(t * q_floats * 4);                  // q
        add(t * q_floats * 4);                  // attention out FP32
        add(t * q_floats * 2);                  // gated attention BF16
        // block_rest releases the attention output before mlp. The BF16
        // product survives the gate/up plane, which ends before the down
        // projection. head_logits runs after the last block scope closes.
        const auto product = round_up(t * std::size_t(width) * 2, kAlign);
        const auto gate_up = mlp_rows * 2 * std::size_t(width) * 4;
        auto block         = product + std::max(gate_up, t * h * 4);
        // A pass in runs of rows holds the exchanged rows beside one run's middle rows and plane.
        if (team != nullptr) {
            const auto run = std::size_t(run_rows(int(t)));
            block = std::max(block, round_up(t * h * 4, kAlign) +
                                        round_up(run * std::size_t(width) * 2, kAlign) + gate_up);
        }
        // The head's FP32 plane; of a divided one, beside the capped rows that cross.
        auto logits = round_up(std::size_t(kHeadRows) * head_rows * 4, kAlign);
        if (model.head_divided()) {
            logits += round_up(std::size_t(kHeadRows) * (root() ? vocab : head_valid) * 2, kAlign) +
                      team->ranks() * kAlign;
        }
        add(std::max(block, logits));
        add(t * std::size_t(prefill_ring) * 2); // sliding-window mask
        add(t * 2 * 4);                         // its attention windows
        add(t * 2 * 4);                         // the full-attention mask's windows
        if (kv_heads > 0) {
            add(gguf::flash_attention_workspace_bytes(head_dim, query_heads, kv_heads, int(t)));
        }
        std::size_t linear = 0;
        if (head_rows > 0) { linear = linear_bytes(head, kHeadRows); }
        // The blocks of a GGUF differ in their formats. A rank past the KV heads runs no attention
        // projections.
        for (const LayerPlan& p : layers) {
            linear = std::max(
                {linear, linear_bytes(p.gate_up, int(mlp_rows)), linear_bytes(p.down, int(t))});
            if (exact_middle(p.gate_up, 1, int(t))) { // its slab of rows
                linear = std::max(linear, ops::detail::nvfp4_cublas_exact_bytes(
                                              width, p.gate_up.parts.front().weight.k));
            }
            if (kv_heads > 0) {
                linear = std::max({linear, linear_bytes(p.qkvg, int(t)),
                                   linear_bytes(p.output, int(t))});
            }
            if (options.fast_prefill_int8_cores) {
                const int chunk = int(options.prefill_chunk);
                linear = std::max({linear, int8_core_bytes(p.gate_up, std::min(chunk, kMlpRows)),
                                   int8_core_bytes(p.down, chunk)});
                if (kv_heads > 0) {
                    linear = std::max(
                        {linear, int8_core_bytes(p.qkvg, chunk), int8_core_bytes(p.output, chunk)});
                }
            }
            if (options.fast_prefill) {
                // Beside a call's int8 rows; a pass in runs of rows keeps the two matrices of its
                // loop at once.
                const auto forms = [&](std::size_t a, std::size_t b, int cols) {
                    return (team != nullptr ? a + b : std::max(a, b)) +
                           ops::detail::nvfp4_cublas_multiply_bytes(cols, int(t));
                };
                const auto bytes = [&](const auto& w) { return int8_bytes(w, int(t)); };
                linear = std::max(linear,
                                  forms(bytes(p.gate_up), bytes(p.down), std::max(hidden, width)));
                if (kv_heads > 0) {
                    const auto qkvg = options.fast_prefill_attention ? bytes(p.qkvg) : 0;
                    linear          = std::max(
                        linear, forms(qkvg, bytes(p.output), std::max(hidden, int(q_floats))));
                }
            }
        }
        add(linear);
        add(mixed_staging_bytes()); // a mixed projection's host rows (routed)
        if (kv.quantized()) { // a decode call's F16 rows of a quantized full block
            add(std::size_t(decode_rows()) * 2 * kv_heads * head_dim * sizeof(__half));
        }
        if (kv.sealed() && kv_heads > 0) { // a pass's staged rows and its attention
            add(t * 2 * kv_heads * head_dim * sizeof(__half));
            add(std::max(sealed.workspace_bytes(1, int(t)),
                         sealed.workspace_bytes(decode_rows(), 1)));
        }
        add(kernels::decode_attention_workspace_floats(
                decode_rows(), query_heads, std::max(decode_splits_full, decode_splits_sliding)) *
            4);
        return bytes + (std::size_t(16) << 20);
    }

    // ---- KV storage -------------------------------------------------------------------------------

    // Stores F16 rows [src_first, src_first + rows) of a block's staging (head stride
    // src_head_stride) into its planes: slot dst_first + r of `sequence`, or with `slots` and
    // `sequences` (a decode call) row r's.
    void store_rows(const LayerPlan& p, const __half* k, const __half* v,
                    std::int64_t src_head_stride, int src_first, int rows, int dst_first,
                    int sequence, const std::int32_t* slots, const std::int32_t* sequences) {
        for (const auto& [src, plane] : {std::pair{k, p.k_plane}, std::pair{v, p.v_plane}}) {
            kernels::KvStoreArgs store;
            store.src             = src;
            store.src_head_stride = src_head_stride;
            store.src_first       = src_first;
            store.dst_slots       = slots;
            store.dst_first       = dst_first;
            store.sequences       = sequences;
            store.sequence        = sequence;
            store.rows            = rows;
            store.heads           = kv_heads;
            store.dst             = plane;
            kernels::kv_store(store, stream);
        }
    }

    [[nodiscard]] static models::SealedSequences::Layer sealed_layer(const LayerPlan& p) {
        return {.keys   = static_cast<std::uint8_t*>(p.k_codes.p),
                .values = static_cast<std::uint8_t*>(p.v_codes.p),
                .edges  = static_cast<std::uint8_t*>(p.edges.p)};
    }

    // Seals the pages that `sequence`'s rows [first, end) completed, once a decode step or a
    // verification's kept rows are the sequence's.
    void seal_rows(std::uint32_t sequence, std::uint32_t first, std::uint32_t end) {
        if (!kv.sealed() || kv_heads == 0 || first / kPagedKVPageSize == end / kPagedKVPageSize) {
            return;
        }
        std::vector<models::SealedSequences::Layer> full;
        for (const LayerPlan& p : layers) {
            if (p.full) { full.push_back(sealed_layer(p)); }
        }
        sealed.seal(full, sequence, first, end, stream);
    }

    // A call of `rows` rows over a sealed full block: queries [rows][query heads][D] in FP32 and
    // the staged keys and values [rows][KV heads][D] in F16.
    [[nodiscard]] models::SealedSequences::Call sealed_call(float* q, __half* k, __half* v,
                                                            int call_width, int batch) const {
        models::SealedSequences::Call call;
        call.queries = Tensor(q, DType::FP32, {head_dim, query_heads, call_width, batch});
        call.keys    = Tensor(k, DType::FP16, {head_dim, kv_heads, call_width, batch});
        call.values  = Tensor(v, DType::FP16, {head_dim, kv_heads, call_width, batch});
        call.width   = call_width;
        call.batch   = batch;
        call.scale   = 1.0f / std::sqrt(float(head_dim));
        return call;
    }

    // ---- Staging and products ---------------------------------------------------------------------

    // Tokens, positions, and when given sequences, a branch pass's slots and branch starts, to the
    // device.
    void stage(std::span<const std::int32_t> a, std::span<const std::int32_t> b,
               std::span<const std::int32_t> c, std::span<const std::int32_t> g = {},
               std::span<const std::int32_t> k = {}) {
        staged->synchronize();
        auto* host             = static_cast<std::int32_t*>(h_staging->data());
        const std::size_t rows = staging_rows();
        if (a.size() > rows || b.size() > rows || c.size() > rows || g.size() > rows ||
            k.size() > rows) {
            throw std::invalid_argument("muse_glimmer executor: staging overflow");
        }
        std::copy(a.begin(), a.end(), host);
        std::copy(b.begin(), b.end(), host + rows);
        std::copy(c.begin(), c.end(), host + 2 * rows);
        std::copy(g.begin(), g.end(), host + 3 * rows);
        std::copy(k.begin(), k.end(), host + 4 * rows);
        CUDA_CHECK(cudaMemcpyAsync(d_tokens.p, host, a.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_positions.p, host + rows, b.size() * 4,
                                   cudaMemcpyHostToDevice, stream));
        if (!c.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_sequences.p, host + 2 * rows, c.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (!g.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_slots.p, host + 3 * rows, g.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (!k.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_starts.p, host + 4 * rows, k.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        staged->record(stream);
    }

    // The staged tokens' rows, normalized (the embedding's weightless norm), into FP32 h [T][H].
    void embed(int tokens, float* h) {
        const auto* ids = static_cast<const std::int32_t*>(d_tokens.p);
        if (block_table) {
            if (table_scales.input) {
                ops::detail::scaled_embed(*block_table, table_scales, ids, tokens, h, nullptr,
                                          stream);
            } else {
                ops::detail::table_rows(*block_table, ids, tokens, h, hidden, stream);
            }
            kernels::rms_norm(h, nullptr, hidden, tokens, eps, nullptr, h, stream);
        } else {
            kernels::embed(embedding, ids, tokens, eps, h, nullptr, stream);
        }
    }

    // ---- AW1 M2: tensor-class residency ---------------------------------------------------------
    //
    // Model::placement() says where each layer matrix lives; one plan derived from it here placement_routes
    // every block projection: entirely on the device, entirely on the host (HostRows on CPU
    // threads, M1's mechanism), or mixed, each part by its own residency. A wide prompt pass
    // streams exactly the host matrices through a device ring instead (stream_*). The placement_routes are
    // keyed by the projection object in `layers`, never by a weight pointer, and every part's
    // address space is checked against the plan before anything reads it.

    // One block projection of layer li: its object, parts, class and the layer matrices it holds.
    struct ProjectionRef {
        const void* key = nullptr;
        std::vector<const ops::SingleProjectionWeight*> parts;
        ProjectionClass cls = ProjectionClass::Qkvg;
        std::vector<LayerMatrix> matrices;
    };

    [[nodiscard]] std::vector<ProjectionRef> block_projections(std::size_t li) const {
        const LayerPlan& p = layers[li];
        using M            = LayerMatrix;
        std::vector<ProjectionRef> out;
        if (kv_heads > 0) {
            ProjectionRef q{&p.qkvg, {}, ProjectionClass::Qkvg,
                            {M::Query, M::Key, M::Value, M::AttentionGate}};
            for (const auto& part : p.qkvg.parts) { q.parts.push_back(&part); }
            out.push_back(std::move(q));
            out.push_back({&p.output, {&p.output}, ProjectionClass::Output, {M::Output}});
        }
        ProjectionRef g{&p.gate_up, {}, ProjectionClass::GateUp, {M::MlpGate, M::MlpUp}};
        for (const auto& part : p.gate_up.parts) { g.parts.push_back(&part); }
        out.push_back(std::move(g));
        out.push_back({&p.down, {&p.down}, ProjectionClass::Down, {M::MlpDown}});
        return out;
    }

    // Each part's residency from the plan: a part per matrix (a GGUF's), or one stored parent
    // whose matrices must agree.
    [[nodiscard]] std::vector<bool> part_hosts(const ProjectionRef& pr, std::size_t li) const {
        const auto& placement = model.placement();
        std::vector<bool> host(pr.parts.size(), false);
        if (placement.empty()) { return host; }
        const LayerPlacement& lp = placement[li];
        if (pr.parts.size() == pr.matrices.size()) {
            for (std::size_t i = 0; i < host.size(); ++i) { host[i] = lp.on_host(pr.matrices[i]); }
            return host;
        }
        const bool first = lp.on_host(pr.matrices.front());
        for (const LayerMatrix m : pr.matrices) {
            if (lp.on_host(m) != first) {
                throw std::invalid_argument(
                    "--tensor-residency: layer " + std::to_string(li) +
                    " stores these matrices as one parent; they take one residency");
            }
        }
        host.assign(host.size(), first);
        return host;
    }

    [[nodiscard]] static std::size_t matrix_bytes(const Weight& w) {
        if (is_stq(w.qtype)) {
            return std::size_t(stq_row_bytes(w.qtype, w.k)) * std::size_t(w.n);
        }
        return std::size_t(w.k / gguf_block_shape(w.qtype).elements) *
               gguf_block_shape(w.qtype).bytes * std::size_t(w.n);
    }

    static const char* class_name(ProjectionClass c) {
        switch (c) {
        case ProjectionClass::Qkvg: return "qkvg";
        case ProjectionClass::Output: return "output";
        case ProjectionClass::GateUp: return "gate_up";
        case ProjectionClass::Down: return "down";
        }
        return "?";
    }

    // The matrix is where the plan says: mapped pinned host memory the CPU reads at the same
    // address, or device memory. No CPU thread dereferences a device pointer.
    void check_space(const Weight& w, bool host, std::size_t li, ProjectionClass cls) const {
        cudaPointerAttributes a{};
        CUDA_CHECK(cudaPointerGetAttributes(&a, w.qdata));
        const bool ok = host ? a.type == cudaMemoryTypeHost : a.type == cudaMemoryTypeDevice;
        if (!ok) {
            throw std::logic_error("muse placement: layer " + std::to_string(li) + " " +
                                   class_name(cls) + " matrix is not in " +
                                   (host ? "CPU-addressable mapped host" : "device") +
                                   " memory as planned");
        }
    }

    void plan_routes() {
        if (team != nullptr || model.placement().empty()) { return; }
        // NINFER_HOST_ROWS=0 leaves the host matrices to the GPU, which reads them over the bus:
        // the reference the CPU's rows are compared with.
        const char* cpu = std::getenv("NINFER_HOST_ROWS");
        const bool on_cpu = !(cpu != nullptr && cpu[0] == '0');
        struct Job {
            const void* key;
            std::vector<const Weight*> parts;
        };
        std::vector<Job> jobs;
        int max_k = 0, max_rows = 0;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            for (const ProjectionRef& pr : block_projections(li)) {
                const std::vector<bool> host = part_hosts(pr, li);
                Route r;
                r.cls   = pr.cls;
                r.layer = int(li);
                r.host  = host;
                r.units.assign(pr.parts.size(), -1);
                Job job{pr.key, {}};
                int rows = 0;
                for (std::size_t i = 0; i < pr.parts.size(); ++i) {
                    const Weight& w = pr.parts[i]->weight;
                    check_space(w, host[i], li, pr.cls);
                    if (!host[i]) { continue; }
                    if (!HostRows::takes(w)) {
                        throw std::invalid_argument(
                            "--host-layers-from / --tensor-residency: a host matrix has no CPU "
                            "rows (GGUF blocks of a CPU format needed)");
                    }
                    job.parts.push_back(&w);
                    rows += w.n;
                    max_k = std::max(max_k, w.k);
                }
                if (job.parts.empty()) { continue; }
                r.any_host = true;
                r.all_host = job.parts.size() == pr.parts.size();
                max_rows   = std::max(max_rows, rows);
                placement_routes.emplace(pr.key, std::move(r));
                jobs.push_back(std::move(job));
            }
        }
        if (placement_routes.empty() || !on_cpu) { return; }
        HostRowsOptions o;
        if (const char* v = std::getenv("NINFER_HOST_ROWS_THREADS")) {
            o.threads = std::uint32_t(std::atoi(v));
        }
        if (const char* v = std::getenv("NINFER_HOST_ROWS_PER_THREAD")) {
            o.per_thread = std::uint32_t(std::atoi(v));
        }
        o.max_tokens = std::max(decode_rows(), 64);
        host_rows    = std::make_unique<HostRows>(device.rank(rank), o, max_k, max_rows);
        for (const Job& job : jobs) { placement_routes.at(job.key).tag = host_rows->add(job.parts); }
        if (pages != nullptr) {
            pages->set_recall([this](std::uint32_t need) {
                if (loan && options.sequences == 1 && need < pages->pages()) {
                    plan_loan(need);
                } else {
                    release_loan();
                }
            });
            if (const char* v = std::getenv("NINFER_FFN_LOAN_MIB")) {
                loan_limit = std::size_t(std::atoll(v)) << 20;
            }
        }
        if (const char* mode = std::getenv("NINFER_FFN_TRANSPORT"); mode && *mode != '0') {
            const std::string format(mode);
            if (format != "split134" && format != "huffman") {
                throw std::invalid_argument("NINFER_FFN_TRANSPORT: expected split134 or huffman");
            }
            compact_gates = std::getenv("NINFER_FFN_COMPACT_GATES") != nullptr;
            if (std::getenv("NINFER_VRAM_FILL_MODE") &&
                std::string(std::getenv("NINFER_VRAM_FILL_MODE")) != "whole") {
                throw std::invalid_argument("FFN transport requires whole-matrix fill");
            }
            for (const auto& job : jobs) {
                const Route& r = placement_routes.at(job.key);
                if (r.cls != ProjectionClass::GateUp && r.cls != ProjectionClass::Down) {
                    continue;
                }
                if (job.parts.size() > 2) { continue; }
                host_rows->pack_ffn(r.tag, r.cls == ProjectionClass::GateUp, format == "huffman",
                                    compact_gates);
                for (const auto* w : job.parts) {
                    if (host_rows->transport(w->qdata)) {
                        restore_bytes = std::max(restore_bytes, round_up(matrix_bytes(*w), kAlign));
                    }
                }
            }
            if (compact_gates) {
                for (std::size_t li = 1; li < layers.size(); ++li) {
                    const auto* down = route_of(&layers[li - 1].down);
                    const auto* gate = route_of(&layers[li].gate_up);
                    if (down && gate && down->tag >= 0 && gate->tag >= 0) {
                        host_rows->link_gate(down->tag, gate->tag);
                    }
                }
            }
            if (std::getenv("NINFER_FFN_VERIFY")) { host_rows->verify_transport(stream); }
        }
        plan_loan();
    }

    std::size_t resident_size(int tag, std::size_t part) const {
        const auto* packed = host_rows->transport(host_rows->part_host(tag, part), true);
        return packed ? packed->data.size() : host_rows->part_bytes(tag, part);
    }

    const void* resident_source(const void* host) const {
        const auto* packed = host_rows->transport(host, true);
        return packed ? packed->data.data() : host;
    }

    void invalidate_loan_graphs() {
        graphs.clear();
        if (spine != nullptr) { spine->clear_graphs(); }
    }

    void use_matrix(int tag, std::size_t part, const void* data) {
        const auto rows = host_rows->part_rows(tag, part);
        host_rows->set_share(tag, part, rows);
        host_rows->set_resident(tag, part, rows, data);
    }

    // Inkling 2's fixed-address prompt workspace loan (06809403), with the
    // buffers already backed here. A short pass can use the same layout as
    // verification: keep its mask, head and workspace prefixes intact. A wide
    // pass streams every host product and may overwrite all four buffers.
    void plan_free_vram_fill() {
        if (team != nullptr || host_rows == nullptr) { return; }
        const char* env_fill = std::getenv("NINFER_VRAM_FILL");
        if (env_fill && env_fill[0] == '0') { return; }
        const char* env_mib = std::getenv("NINFER_VRAM_FILL_MIB");
        // Auto-claim remaining free VRAM above reserve_mib (works with both static KV and paged KV,
        // because KvPagePool is already allocated before plan_free_vram_fill runs).
        std::size_t reserve_mib = 140;
        if (const char* v = std::getenv("NINFER_VRAM_FILL_RESERVE_MIB")) {
            reserve_mib = std::size_t(std::max(64, std::atoi(v)));
        }
        std::size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const std::size_t reserve = (reserve_mib << 20) + (receives_media ? media_io_bytes : 0);
        std::size_t avail = free_bytes > reserve ? free_bytes - reserve : 0;
        if (env_mib != nullptr) {
            avail = std::min(avail, std::size_t(std::atoll(env_mib)) << 20);
        }
        if (avail < (std::size_t(32) << 20)) { return; }

        struct Candidate {
            int tag;
            std::size_t part;
            int total_rows;
            std::size_t row_bytes;
            std::size_t bytes;
            bool is_gate_up;
            std::size_t num_parts;
        };
        std::vector<Candidate> cands;
        std::size_t total_host_bytes = 0;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            for (const ProjectionRef& pr : block_projections(li)) {
                if (pr.cls != ProjectionClass::GateUp && pr.cls != ProjectionClass::Down) { continue; }
                const auto* r = route_of(pr.key);
                if (!r || r->tag < 0) { continue; }
                const std::size_t np = host_rows->parts(r->tag);
                for (std::size_t part = 0; part < np; ++part) {
                    if (host_rows->resident_rows(r->tag, part) > 0 ||
                        loaned.contains(host_rows->part_host(r->tag, part))) {
                        continue;
                    }
                    const int tr = host_rows->part_rows(r->tag, part);
                    const std::size_t b = resident_size(r->tag, part);
                    cands.push_back({r->tag, part, tr, b / std::size_t(tr), b,
                                     pr.cls == ProjectionClass::GateUp, np});
                    total_host_bytes += b;
                }
            }
        }
        if (cands.empty() || total_host_bytes == 0) { return; }

        std::string mode = "whole";
        if (const char* v = std::getenv("NINFER_VRAM_FILL_MODE")) { mode = v; }
        double frac_cap = 1.0;
        bool has_frac_cap = false;
        if (const char* v = std::getenv("NINFER_VRAM_FILL_FRAC")) {
            frac_cap = std::clamp(std::atof(v), 0.0, 1.0);
            has_frac_cap = true;
        }

        struct PlanItem {
            int tag;
            std::size_t part;
            int rows;
            int total_rows;
            std::size_t bytes;
            std::size_t offset;
        };
        std::vector<PlanItem> plan;
        std::size_t used = 0;

        if (mode == "whole") {
            // Prioritize non-Q4_K matrices (slow on CPU: IQ*, Q5_K, Q6_K, Q3_K, STQ) over
            // 64 GB/s tiled Q4_K, and within each tier prefer gate (part 0 of 2-part gate_up)
            // for GPU/CPU overlap, then down, then up.
            std::vector<std::size_t> order(cands.size());
            std::iota(order.begin(), order.end(), std::size_t(0));
            const auto rank_of = [&](std::size_t idx) {
                const auto& c = cands[idx];
                const QType qt = host_rows->part_qtype(c.tag, c.part);
                const int cpu_fast = (qt == QType::GGUF_Q4_K) ? 1 : 0;
                const int role = (c.is_gate_up && c.num_parts >= 2 && c.part == 0) ? 0
                                 : (!c.is_gate_up ? 1 : 2);
                return std::make_tuple(cpu_fast, role, idx);
            };
            std::stable_sort(order.begin(), order.end(),
                             [&](std::size_t a, std::size_t b) { return rank_of(a) < rank_of(b); });
            for (std::size_t idx : order) {
                const auto& c = cands[idx];
                const std::size_t aligned = round_up(c.bytes, kAlign);
                if (used + aligned > avail) { continue; }
                plan.push_back({c.tag, c.part, c.total_rows, c.total_rows, c.bytes, used});
                used += aligned;
            }
        } else {
            const std::size_t align_slack = cands.size() * kAlign;
            const std::size_t eff_avail = avail > align_slack ? avail - align_slack : 0;
            double frac = std::min(1.0, double(eff_avail) / double(total_host_bytes));
            if (has_frac_cap) { frac = std::min(frac, frac_cap); }
            for (const auto& c : cands) {
                double part_frac = frac;
                if (c.is_gate_up && c.num_parts == 2 && frac < 0.9999) {
                    if (c.part == 0) {
                        part_frac = std::min(1.0, 2.0 * frac);
                    } else {
                        part_frac = std::max(0.0, 2.0 * frac - 1.0);
                    }
                }
                int rows = part_frac >= 0.9999
                               ? c.total_rows
                               : (int(double(c.total_rows) * part_frac) / 32) * 32;
                rows = std::clamp(rows, 0, c.total_rows);
                if (rows <= 0) { continue; }
                std::size_t b = std::size_t(rows) * c.row_bytes;
                std::size_t aligned = round_up(b, kAlign);
                while (rows > 0 && used + aligned > avail) {
                    rows = std::max(0, ((rows - 1) / 32) * 32);
                    b = std::size_t(rows) * c.row_bytes;
                    aligned = round_up(b, kAlign);
                }
                if (rows <= 0) { continue; }
                plan.push_back({c.tag, c.part, rows, c.total_rows, b, used});
                used += aligned;
            }
        }
        if (plan.empty() || used == 0) { return; }
        vram_fill = DeviceBuffer(used);
        std::size_t whole_count = 0, partial_count = 0;
        for (const auto& p : plan) {
            auto* dst = static_cast<std::byte*>(vram_fill.p) + p.offset;
            const auto* host = host_rows->part_host(p.tag, p.part);
            CUDA_CHECK(cudaMemcpyAsync(dst, resident_source(host), p.bytes, cudaMemcpyHostToDevice, stream));
            host_rows->set_share(p.tag, p.part, p.rows);
            host_rows->set_resident(p.tag, p.part, p.rows, dst);
            permanent_parts.push_back({p.tag, p.part, p.rows, dst});
            if (p.rows == p.total_rows) {
                permanent_resident.emplace(host, dst);
                ++whole_count;
            } else {
                ++partial_count;
            }
        }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        std::fprintf(stderr,
                     "muse placement: permanent VRAM fill %.1f MiB / %.1f MiB host FFN (mode=%s, "
                     "%zu whole + %zu partial slices, %zu MiB left free)\n",
                     double(used) / 1048576.0, double(total_host_bytes) / 1048576.0,
                     mode.c_str(), whole_count, partial_count,
                     (free_bytes > used ? free_bytes - used : 0) >> 20);
    }

    void plan_idle_matrices() {
        if (!can_span() || stream_rows <= 1) { return; }
        const auto narrow = std::size_t(stream_rows - 1);
        const auto head_r = std::max(narrow, std::size_t(decode_rows()));
        DeviceSpan spare{};
        const auto try_place = [&](int tag, std::size_t part, void* base, std::size_t size,
                                   std::size_t& at) {
            if (tag < 0 || part >= host_rows->parts(tag)) { return; }
            if (host_rows->resident_rows(tag, part) > 0) { return; }
            const auto b = resident_size(tag, part);
            if (b > size - at || loaned.contains(host_rows->part_host(tag, part)) ||
                std::any_of(idle_matrices.begin(), idle_matrices.end(),
                            [&](const auto& m) { return m.tag == tag && m.part == part; })) {
                return;
            }
            void* dst = static_cast<std::byte*>(base) + at;
            idle_matrices.push_back({tag, part, dst});
            use_matrix(tag, part, dst);
            at += round_up(b, kAlign);
        };
        const auto lend = [&](void* base, std::size_t size, std::size_t keep) {
            if (base == nullptr || size <= keep) { return; }
            auto at = round_up(keep, kAlign);
            for (auto i = layers.rbegin(); i != layers.rend() && at < size; ++i) {
                if (const auto* r = route_of(&i->gate_up); r && host_rows->parts(r->tag) >= 2) {
                    try_place(r->tag, 0, base, size, at);
                }
            }
            for (auto i = layers.rbegin(); i != layers.rend() && at < size; ++i) {
                if (const auto* r = route_of(&i->down); r) {
                    try_place(r->tag, 0, base, size, at);
                }
            }
            for (auto i = layers.rbegin(); i != layers.rend() && at < size; ++i) {
                if (const auto* r = route_of(&i->gate_up); r && host_rows->parts(r->tag) >= 2) {
                    try_place(r->tag, 1, base, size, at);
                }
            }
            if (at < size && size - at > spare.bytes) {
                spare = {static_cast<std::byte*>(base) + at, size - at};
            }
        };
        lend(stream_ring.p, compact_gates ? ring_bytes : stream_ring.bytes, 0);

        if (mask_full.p && mask_full.bytes > 0) {
            lend(mask_full.p, mask_full.bytes, narrow * global_slots * 2);
        }
        lend(logits_bf16.p, logits_bf16.bytes, head_r * vocab * 2);
        lend(workspace->base(), workspace_bytes, plan_workspace(narrow));
        host_rows->set_row_staging(spare);
        idle_dirty = !idle_matrices.empty();
        std::size_t free_after = 0, total_after = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_after, &total_after));
        std::fprintf(stderr, "muse placement: %zu extra FFN matrices in idle prompt buffers, "
                             "%zu MiB for GPU row staging, %zu MiB VRAM free after placement\n",
                     idle_matrices.size(), spare.bytes >> 20, free_after >> 20);
    }

    void plan_head_alias() {
        if (const char* v = std::getenv("NINFER_PREFILL_HEAD_ALIAS"); v && v[0] == '0') {
            return;
        }
        if (team != nullptr || options.sequences != 1 || head_rows <= 0 || !can_span() ||
            !(is_gguf(head.weight.qtype) || is_stq(head.weight.qtype)) ||
            head.weight.qdata == nullptr) {
            return;
        }
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, head.weight.qdata) != cudaSuccess ||
            attr.type != cudaMemoryTypeDevice) {
            return;
        }
        const std::size_t bytes = matrix_bytes(head.weight);
        if (bytes < (std::size_t(64) << 20)) { return; }
        head_backup = std::make_unique<PinnedHostBuffer>(bytes);
        CUDA_CHECK(cudaMemcpyAsync(head_backup->data(), head.weight.qdata, bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        head_alias_bytes = bytes;
        std::fprintf(stderr, "muse placement: prefill head alias %.1f MiB armed (fixed-VA backup)\n",
                     double(bytes) / 1048576.0);
    }

    // Outside graph capture. Consecutive wide calls need no intervening refill.
    void ensure_idle_matrices() {
        if (!idle_dirty) { return; }
        for (const auto& m : idle_matrices) {
            CUDA_CHECK(cudaMemcpyAsync(m.data, resident_source(host_rows->part_host(m.tag, m.part)),
                                       resident_size(m.tag, m.part),
                                       cudaMemcpyHostToDevice, stream));
        }
        if (full_stage_kv.p && full_stage_kv.bytes > 0) { full_stage_dirty = true; }
        idle_dirty = false;
    }

    void prepare_full_stage_kv() {
        if (!full_stage_kv.p || full_stage_kv.bytes == 0) { return; }
        if (full_stage_dirty) {
            CUDA_CHECK(cudaMemsetAsync(full_stage_kv.p, 0, full_stage_kv.bytes, stream));
            full_stage_dirty = false;
        }
        if (!idle_matrices.empty()) { idle_dirty = true; }
    }

    void clear_pool_matrices() {
        host_rows->release_resident();
        for (const auto& m : permanent_parts) {
            host_rows->set_share(m.tag, m.part, m.rows);
            host_rows->set_resident(m.tag, m.part, m.rows, m.data);
        }
        for (const auto& m : idle_matrices) { use_matrix(m.tag, m.part, m.data); }
        loaned.clear();
    }

    // The loan: whole matrices, while the KV page pool has granules no sequence reaches.
    // Prefer one side of each joint product. Its resident GPU work overlaps the other
    // side's CPU rows instead of serializing an entire layer on the device.
    void plan_loan(std::uint32_t required = 0) {
        if (loan_limit == 0 || host_rows == nullptr || pages == nullptr) { return; }
        if (loan && options.sequences != 1) { return; }
        std::uint32_t largest_grant = 0;
        for (std::uint32_t sequence = 0; sequence < options.sequences; ++sequence) {
            largest_grant = std::max(largest_grant, pages->granted(sequence));
            if (sequence < positions.size()) {
                largest_grant = std::max(largest_grant, positions[sequence]);
            }
        }
        std::uint32_t max_positions = 8192;
        if (const char* v = std::getenv("NINFER_FFN_LOAN_MAX_POSITIONS")) {
            max_positions = std::uint32_t(std::stoul(v));
        }
        if (largest_grant > max_positions) {
            if (required) { release_loan(); }
            return;
        }
        const std::size_t granule = pages->page_bytes();
        const auto capacity = std::min(loan_limit, std::size_t(pages->pages()) * granule);
        // Reserve the first KV tile even at startup. On a growth callback
        // keep the entire prefix that still fits; only the tail changes hands.
        const auto free = options.sequences == 1
            ? pages->pages() - std::max({required, pages->held(0), pages->pages_for(0, 1)})
            : pages->available();
        const auto want = std::min(capacity, std::size_t(free) * granule);
        if (want < granule) { return release_loan(); }
        std::vector<std::pair<int, std::size_t>> pick;
        std::vector<std::pair<int, std::size_t>> other;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            for (const ProjectionRef& pr : block_projections(li)) {
                if (pr.cls != ProjectionClass::GateUp && pr.cls != ProjectionClass::Down) {
                    continue;
                }
                const auto found = placement_routes.find(pr.key);
                if (found == placement_routes.end() || found->second.tag < 0) { continue; }
                const int tag = found->second.tag;
                for (std::size_t part = 0; part < host_rows->parts(tag); ++part) {
                    if (std::any_of(idle_matrices.begin(), idle_matrices.end(),
                                    [&](const auto& m) { return m.tag == tag && m.part == part; })) {
                        continue;
                    }
                    const bool overlap = host_rows->parts(tag) > 1 && part == 0;
                    (overlap ? pick : other).emplace_back(tag, part);
                }
            }
        }
        pick.insert(pick.end(), other.begin(), other.end());
        std::size_t bytes = 0;
        std::erase_if(pick, [&](const auto& item) {
            const auto b = resident_size(item.first, item.second);
            if (bytes + b > want) { return true; }
            bytes += b;
            return false;
        });
        if (pick.empty() || bytes < granule) { return release_loan(); }
        bytes = (bytes + granule - 1) / granule * granule;
        if (bytes == loan_bytes && pick.size() == loaned.size()) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        invalidate_loan_graphs();
        if (!loan) {
            loan = std::make_unique<GrowableRegion>(round_up(capacity, granule),
                                                     pages->region_options());
        }
        if (bytes > loan_bytes && !loan->map(loan_bytes, bytes - loan_bytes)) {
            if (!loan_bytes) { loan.reset(); }
            return;
        }
        const auto previous = loaned;
        if (loan_bytes) { clear_pool_matrices(); }
        if (bytes < loan_bytes) { loan->unmap(bytes, loan_bytes - bytes); }
        loan_keep = loan_bytes = bytes;
        std::size_t at = 0;
        for (const auto& [tag, part] : pick) {
            const std::uint64_t b = resident_size(tag, part);
            auto* into           = static_cast<std::uint8_t*>(loan->data()) + at;
            const auto* host = host_rows->part_host(tag, part);
            const auto old = previous.find(host);
            if (old == previous.end() || old->second != at) {
                CUDA_CHECK(cudaMemcpyAsync(into, resident_source(host), b, cudaMemcpyHostToDevice, stream));
            }
            use_matrix(tag, part, into);
            loaned.emplace(host, at);
            at += std::size_t(b);
        }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        std::fprintf(stderr,
                     "muse placement: FFN device loan %.1f MiB in %zu whole matrices, mapped from "
                     "the KV page pool's free granules\n",
                     double(bytes) / 1048576.0, pick.size());
    }

    // The loan goes back to the pool before the KV grows into it.
    void release_loan() {
        if (!loan) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        invalidate_loan_graphs();
        clear_pool_matrices();
        loan.reset();
        loan_keep = loan_bytes = 0;
        std::fprintf(stderr, "muse placement: the FFN device loan went back to the KV page pool\n");
    }

    [[nodiscard]] const Route* route_of(const void* key) const {
        if (placement_routes.empty()) { return nullptr; }
        const auto found = placement_routes.find(key);
        return found == placement_routes.end() ? nullptr : &found->second;
    }

    // Device bytes of the prompt streaming ring (0: no host matrices or streaming off): the most
    // any one projection needs at once. The idle logits supply another slot during the pass.
    [[nodiscard]] std::size_t stream_plan_bytes() const {
        if (team != nullptr || model.placement().empty()) { return 0; }
        int rows = 36;
        if (const char* v = std::getenv("NINFER_STREAM_ROWS")) { rows = std::atoi(v); }
        if (rows <= 0) { return 0; }
        std::size_t widest = 0;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            for (const ProjectionRef& pr : block_projections(li)) {
                const std::vector<bool> host = part_hosts(pr, li);
                std::size_t bytes = 0;
                for (std::size_t i = 0; i < pr.parts.size(); ++i) {
                    if (!host[i]) { continue; }
                    const std::size_t b = round_up(matrix_bytes(pr.parts[i]->weight), kAlign);
                    bytes += b;
                }
                widest = std::max(widest, bytes);
            }
        }
        if (widest == 0) { return 0; }
        // The startup budget holds the least ring that works (one projection's host matrices);
        // plan_streaming adds look-ahead from what is actually free.
        return widest;
    }

    // Bytes of FP32 staging a mixed projection's host rows take (0: no mixed projection).
    [[nodiscard]] std::size_t mixed_staging_bytes() const {
        if (team != nullptr || model.placement().empty()) { return 0; }
        std::size_t rows = 0;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            for (const ProjectionRef& pr : block_projections(li)) {
                const std::vector<bool> host = part_hosts(pr, li);
                const auto count = std::count(host.begin(), host.end(), true);
                if (count == 0 || std::size_t(count) == host.size()) { continue; }
                std::size_t r = 0;
                for (std::size_t i = 0; i < host.size(); ++i) {
                    if (host[i]) { r += std::size_t(pr.parts[i]->weight.n); }
                }
                rows = std::max(rows, r);
            }
        }
        return rows == 0 ? 0 : round_up(staging_rows() * rows * 4, kAlign);
    }

    // The ring, its copy stream and each host matrix's events, in the order a pass reads them.
    // Without room for the ring wide prompt passes stay on the CPU's rows, which the log says.
    void plan_streaming() {
        if (placement_routes.empty()) { return; }
        if (const char* v = std::getenv("NINFER_STREAM_ROWS")) { stream_rows = std::atoi(v); }
        if (stream_rows <= 0 && restore_bytes) {
            throw std::invalid_argument("FFN transport requires a prompt ring");
        }
        if (stream_rows <= 0) { return; }
        // A pass too wide for the vector kernels' one-column form (GgufColumnsAlone) must stream,
        // or its device matrices would take the matrix kernels' order beside the CPU's.
        if (!m1_prompt_order) { stream_rows = std::min(stream_rows, gguf::kWideVectorColumns + 1); }
        const std::size_t least = stream_plan_bytes();
        std::size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        // Look-ahead (copies of the next matrices while a projection computes) from the memory
        // left once what startup reserves beside the workspace (the drafter's state, media rows,
        // the CUDA graphs and kernels) is set aside: at most NINFER_STREAM_RING_MIB (default
        // 1 GiB), never below `least`, never what that reserve needs.
        const std::size_t beside = drafter_bytes() + (receives_media ? media_io_bytes : 0) +
                                   launch_reserve();
        // When KV is statically allocated (pages == nullptr), keep stream_ring compact (256 MiB
        // or least) so plan_free_vram_fill() gets maximum permanent VRAM for FFN weights.
        std::size_t want = pages == nullptr ? std::max(least, std::size_t(256) << 20)
                                            : (std::size_t(1) << 30);
        if (const char* v = std::getenv("NINFER_STREAM_RING_MIB")) {
            want = std::size_t(std::atoll(v)) << 20;
        }
        const std::size_t spare = free_bytes > beside ? free_bytes - beside : 0;
        const std::size_t bytes =
            std::max(least, round_up(std::min(want, spare), std::size_t(2) << 20));
        // The startup check already counted `least` beside that reserve.
        if (restore_bytes && (bytes < least + restore_bytes || bytes > free_bytes ||
                              logits_bf16.bytes < restore_bytes)) {
            throw std::runtime_error("FFN transport: insufficient ring or idle logits");
        }
        if (least == 0 || bytes > free_bytes) {
            std::fprintf(stderr,
                         "muse placement: NO ROOM for the %zu MiB prompt streaming ring (%zu MiB "
                         "free); wide prompt passes stay on the CPU\n",
                         bytes >> 20, free_bytes >> 20);
            return;
        }
        for (std::size_t li = 0; li < layers.size(); ++li) {
            for (const ProjectionRef& pr : block_projections(li)) {
                auto found = placement_routes.find(pr.key);
                if (found == placement_routes.end()) { continue; }
                for (std::size_t i = 0; i < pr.parts.size(); ++i) {
                    if (!found->second.host[i]) { continue; }
                    const Weight& w = pr.parts[i]->weight;
                    found->second.units[i] = int(stream_units.size());
                    stream_units.push_back({w.qdata, matrix_bytes(w)});
                }
            }
        }
        // One raw slot at the ring tail and one in idle logits. Both live
        // through all chunks of a streamed projection. Decode uses only the
        // tail and may still lend the logits to the existing idle matrices.
        ring_bytes  = bytes - restore_bytes;
        stream_ring = DeviceBuffer(bytes);
        if (restore_bytes) {
            host_rows->set_restore_space(static_cast<std::byte*>(stream_ring.p) + ring_bytes);
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        for (StreamUnit& u : stream_units) {
            CUDA_CHECK(cudaEventCreateWithFlags(&u.landed, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&u.done, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&ring_idle, cudaEventDisableTiming));
    }

    // A wide prompt pass streams its host matrices from its start to its end (or failure).
    struct StreamPass {
        Impl& impl;
        StreamPass(Impl& i, int rows) : impl(i) { impl.stream_pass_begin(rows); }
        ~StreamPass() { impl.streaming = false; impl.held.clear(); }
        void finish() const { impl.stream_pass_end(); }
        StreamPass(const StreamPass&)            = delete;
        StreamPass& operator=(const StreamPass&) = delete;
    };

    void stream_pass_begin(int rows) {
        if (compact_gates) { host_rows->begin_pass(); }
        restored[0] = restored[1] = -1;
        streaming = !stream_units.empty() && rows >= stream_rows;
        held.clear();
        ring_head  = 0;
        next_issue = 0;
        if (!streaming) { return; }
        idle_dirty = !idle_matrices.empty();
        for (StreamUnit& u : stream_units) {
            if (const auto perm = permanent_resident.find(u.host); perm != permanent_resident.end()) {
                u.resident = perm->second;
                continue;
            }
            const auto found = loaned.find(u.host);
            const auto* v = restore_bytes ? host_rows->transport(u.host, true) : nullptr;
            u.resident = found != loaned.end() && found->second + (v ? v->data.size() : u.bytes) <= loan_keep
                             ? static_cast<const std::byte*>(loan->data()) + found->second
                             : nullptr;
        }
        // No copy of this pass overwrites ring bytes the previous one's kernels may still read.
        CUDA_CHECK(cudaEventRecord(ring_idle, stream));
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ring_idle, 0));
        issue_ahead();
        if (!stream_logged) {
            stream_logged = true;
            std::fprintf(stderr,
                         "muse placement: first streamed prompt pass of %d rows: %zu host matrices "
                         "through a %zu MiB ring + %zu MiB idle logits; %zu already resident\n",
                         rows, stream_units.size(), ring_bytes >> 20, logits_bf16.bytes >> 20,
                         std::size_t(std::count_if(stream_units.begin(), stream_units.end(),
                             [](const auto& u) { return u.resident != nullptr; })));
        }
    }

    // Join even an unused last-block prefetch before the head or a decode graph writes logits.
    void stream_pass_end() {
        if (!streaming) { return; }
        CUDA_CHECK(cudaEventRecord(ring_idle, copy_stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, ring_idle, 0));
    }

    // As in Mistral 5's logits loan, use an idle logits plane during prefill. Never split
    // a matrix across the two allocations: each kernel takes one contiguous weight.
    [[nodiscard]] std::byte* ring_at(std::size_t off) const {
        return off < ring_bytes ? static_cast<std::byte*>(stream_ring.p) + off
                                : static_cast<std::byte*>(logits_bf16.p) + (off - ring_bytes);
    }

    // Copies the next matrix into the ring if its bytes are free of matrices still to be read.
    bool try_issue() {
        if (next_issue >= int(stream_units.size())) { return false; }
        const StreamUnit& su = stream_units[std::size_t(next_issue)];
        if (su.resident != nullptr) {
            ++next_issue;
            return true;
        }
        const auto* v = restore_bytes ? host_rows->transport(su.host) : nullptr;
        const std::size_t payload = v ? v->data.size() : su.bytes;
        const std::size_t b  = round_up(payload, kAlign);
        if (b > ring_bytes) { throw std::logic_error("muse placement: ring below a matrix"); }
        std::size_t off = ring_head;
        // The encoded sizes vary. Keep the gate and up streams on stable
        // slot boundaries so wrapping a larger neighbor cannot re-copy a gate.
        if (v && ring_bytes >= 2 * restore_bytes) {
            off = ((off + restore_bytes - 1) / restore_bytes) * restore_bytes;
        }
        if (off < ring_bytes && off + b > ring_bytes) { off = ring_bytes; }
        if (off + b > ring_bytes + (restore_bytes ? 0 : logits_bf16.bytes)) { off = 0; }
        const auto overlapping = [&] {
            return std::any_of(held.begin(), held.end(), [&](const RingEntry& e) {
                return e.offset < off + b && off < e.offset + e.bytes;
            });
        };
        while (overlapping()) {
            if (!held.front().released) { return false; }
            CUDA_CHECK(cudaStreamWaitEvent(copy_stream,
                                           stream_units[std::size_t(held.front().unit)].done, 0));
            held.pop_front();
        }
        CUDA_CHECK(cudaMemcpyAsync(ring_at(off), v ? v->data.data() : su.host, payload, cudaMemcpyHostToDevice,
                                   copy_stream));
        CUDA_CHECK(cudaEventRecord(su.landed, copy_stream));
        held.push_back({next_issue, off, b, false});
        ring_head = off + b;
        streamed_bytes += payload;
        ++next_issue;
        return true;
    }

    void issue_ahead() {
        while (try_issue()) {}
    }

    // Matrices before `unit` are free once the kernels issued so far have run: a projection's
    // matrices stay in the ring until the next host projection starts, so a projection that runs
    // in several calls (mlp_middle's planes) reads them each time.
    void release_before(int unit) {
        bool any = false;
        for (RingEntry& e : held) {
            if (e.unit < unit && !e.released) {
                CUDA_CHECK(cudaEventRecord(stream_units[std::size_t(e.unit)].done, stream));
                e.released = true;
                any        = true;
            }
        }
        if (any) { issue_ahead(); }
    }

    void release_projection(const void* key) {
        if (!streaming) { return; }
        if (const Route* r = route_of(key)) {
            release_before(*std::max_element(r->units.begin(), r->units.end()) + 1);
        }
    }

    // Every matrix before `unit` is free (release_before) and none past it is in the ring: the
    // ring starts over at its first byte from `unit`, copying again any of the projection's
    // matrices it already holds, which the stream has not read yet.
    void restart_at(int unit) {
        for (const RingEntry& e : held) {
            if (e.unit >= unit) { continue; }
            CUDA_CHECK(cudaStreamWaitEvent(copy_stream, stream_units[std::size_t(e.unit)].done, 0));
        }
        held.clear();
        ring_head  = 0;
        next_issue = unit;
        ++ring_restarts;
    }

    // The device copies of one projection's host matrices `units` (ascending), which the stream
    // waits for; the ring holds them all at once.
    [[nodiscard]] std::vector<const void*> acquire(std::span<const int> units) {
        release_before(units.front());
        for (int attempt = 0;; ++attempt) {
            bool fits = true;
            while (fits && next_issue <= units.back()) { fits = try_issue(); }
            if (fits) { break; }
            if (attempt > 0) {
                throw std::logic_error("muse placement: the streaming ring cannot hold a "
                                       "projection's host matrices at once");
            }
            restart_at(units.front());
        }
        std::vector<const void*> out;
        for (const int unit : units) {
            // A compressed source is dead once its inverse has read it. The
            // restored projection, however, stays live across every span chunk.
            if (out.size() < 2 && restored[out.size()] == unit) {
                out.push_back(nullptr);
                continue;
            }
            if (const auto* resident = stream_units[std::size_t(unit)].resident) {
                out.push_back(resident);
                continue;
            }
            const auto entry = std::find_if(held.begin(), held.end(), [&](const RingEntry& e) {
                return e.unit == unit && !e.released;
            });
            if (entry == held.end()) {
                throw std::logic_error("muse placement: a streamed matrix left the ring early");
            }
            if (!restore_bytes) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, stream_units[std::size_t(unit)].landed, 0));
            }
            out.push_back(ring_at(entry->offset));
        }
        if (restore_bytes) {
            for (std::size_t i = 0; i < units.size(); ++i) {
                const auto& u = stream_units[std::size_t(units[i])];
                if (!u.resident && out[i]) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, u.landed, 0));
                }
                const auto* v = host_rows->transport(u.host, u.resident != nullptr);
                if (!v) { continue; }
                auto* dst = i == 0 ? static_cast<std::byte*>(stream_ring.p) + ring_bytes
                                   : static_cast<std::byte*>(logits_bf16.p);
                if (restored[i] != units[i]) {
                    kernels::restore_ffn(out[i], dst, v->blocks, v->entropy, stream);
                    restored[i] = units[i];
                    if (!u.resident) {
                        for (auto& e : held) {
                            if (e.unit == units[i] && !e.released) {
                                CUDA_CHECK(cudaEventRecord(u.done, stream));
                                e.released = true;
                                break;
                            }
                        }
                        issue_ahead();
                    }
                }
                out[i] = dst;
            }
        }
        return out;
    }

    // A host projection of t columns, in calls of at most the CPU's widest. `beside` runs once on
    // the stream while the CPU computes the first call (a mixed projection's device parts).
    void host_project(int tag, const __nv_bfloat16* x, float* out, int t,
                      const std::function<void()>* beside = nullptr) {
        const int k = host_rows->k(tag), rows = host_rows->rows(tag);
        for (int at = 0; at < t; at += host_rows->max_tokens()) {
            const int n = std::min(host_rows->max_tokens(), t - at);
            host_rows->project(tag, x + std::int64_t(at) * k, n, out + std::int64_t(at) * rows,
                               stream, workspace.get(), at == 0 ? beside : nullptr);
        }
    }

    // The products of `parts` (rows one part after another, `rows` in all) on the device, each
    // part read from `weights` (its own, a streamed copy, or a mapped host block); parts not in
    // `which` are skipped. The same kernels as an all-device projection: each part's product is
    // its own.
    void device_parts(const __nv_bfloat16* x, std::span<const ops::SingleProjectionWeight> parts,
                      std::span<const Weight> weights, int rows, float* out, int t,
                      const std::vector<bool>* skip = nullptr) {
        const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {parts.front().weight.k, t});
        if (parts.size() == 1) {
            Tensor o(out, DType::FP32, {weights.front().n, t});
            ops::linear(in, weights.front(), o, parts.front().policy, *workspace, stream);
            return;
        }
        std::vector<ops::detail::GgufProduct> products;
        std::int32_t row = 0;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (skip == nullptr || !(*skip)[i]) {
                ops::detail::GgufProduct p;
                p.weight   = &weights[i];
                p.row      = row;
                p.f32      = out;
                p.f32_rows = rows;
                products.push_back(p);
            }
            row += parts[i].weight.n;
        }
        if (!products.empty()) { ops::detail::gguf_project(in, products, *workspace, stream); }
    }

    // The CPU view already checked every scale and minimum in the source.
    // Ring copies and FFN loans keep full, aligned Q4_K blocks. Keep the
    // normal product wherever it would split the reduction across CTAs.
    [[nodiscard]] bool uniform_ffn(const Route& r, int t) const {
        if (!streaming || !r.all_host || r.tag < 0 || t < stream_rows ||
            (r.cls != ProjectionClass::GateUp && r.cls != ProjectionClass::Down) ||
            !host_rows->uniform_q4k(r.tag)) { return false; }
        for (std::size_t i = 0; i < host_rows->parts(r.tag); ++i) {
            if (!gguf::uniform_q4k_fits(host_rows->part_rows(r.tag, i), host_rows->k(r.tag), t)) {
                return false;
            }
        }
        return true;
    }

    void uniform_product(const Route& r, const void* activation, float* out, int t) {
        const auto copies = acquire(r.units);
        for (std::size_t i = 0; i < copies.size(); ++i) {
            const int rows = host_rows->part_rows(r.tag, i);
            gguf::uniform_q4k_matrix(copies[i], rows, host_rows->k(r.tag), activation, t, out,
                                     host_rows->rows(r.tag), stream);
            out += rows;
        }
        ++route_calls[std::size_t(r.cls)][1];
    }

    [[nodiscard]] const Route* packed_down(const LayerPlan& p, int t) const {
        if (!streaming || t > kMlpRows || !gguf_text_blocks) { return nullptr; }
        const auto* r = route_of(&p.down);
        return r && uniform_ffn(*r, t) ? r : nullptr;
    }

    void routed(const __nv_bfloat16* x, std::span<const ops::SingleProjectionWeight> parts,
                int rows, const Route& r, float* out, int t) {
        if (uniform_ffn(r, t)) {
            auto scope = workspace->scope();
            const int k = host_rows->k(r.tag);
            void* act = workspace->alloc_bytes(gguf::matrix_activation_bytes(k, t)).data;
            gguf::quantize_matrix_activation(gguf::GgmlType::Q4_K, x, k, t, nullptr, act, stream);
            return uniform_product(r, act, out, t);
        }
        auto& calls = route_calls[std::size_t(r.cls)];
        std::vector<Weight> weights;
        for (const auto& part : parts) { weights.push_back(part.weight); }
        if (streaming) {
            std::vector<int> units;
            for (std::size_t i = 0; i < parts.size(); ++i) {
                if (r.host[i]) { units.push_back(r.units[i]); }
            }
            const std::vector<const void*> copies = acquire(units);
            for (std::size_t i = 0, u = 0; i < parts.size(); ++i) {
                if (!r.host[i]) { continue; }
                weights[i].qdata   = copies[u];
                weights[i].payload = copies[u++];
            }
            device_parts(x, parts, weights, rows, out, t);
            ++calls[1];
            return;
        }
        if (r.tag < 0) { // NINFER_HOST_ROWS=0: the GPU reads the mapped blocks over the bus
            device_parts(x, parts, weights, rows, out, t);
            ++calls[2];
            return;
        }
        ++calls[0];
        if (r.all_host) { return host_project(r.tag, x, out, t); }
        // Mixed: the device parts run while the CPU computes the host parts' rows, which then go
        // to their rows of `out`.
        auto scope        = workspace->scope();
        const int host_n  = host_rows->rows(r.tag);
        auto* staged      = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(t) * host_n * 4).data);
        const std::function<void()> beside = [&] {
            device_parts(x, parts, weights, rows, out, t, &r.host);
        };
        host_project(r.tag, x, staged, t, &beside);
        int row = 0, at = 0;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            const int n = parts[i].weight.n;
            if (r.host[i]) {
                CUDA_CHECK(cudaMemcpy2DAsync(out + row, std::size_t(rows) * 4, staged + at,
                                             std::size_t(host_n) * 4, std::size_t(n) * 4,
                                             std::size_t(t), cudaMemcpyDeviceToDevice, stream));
                at += n;
            }
            row += n;
        }
    }

    // The plan as it took effect: what is where, by tensor class, and the route each takes.
    void log_placement() const {
        if (team != nullptr || model.placement().empty()) { return; }
        std::size_t dev_g = 0, host_g = 0, dev_s = 0, host_s = 0, dev_f = 0, host_f = 0;
        std::string attention_map, ffn_map;
        int mixed = 0;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            bool a_host = false, a_dev = false, f_host = false, f_dev = false;
            for (const ProjectionRef& pr : block_projections(li)) {
                const std::vector<bool> host = part_hosts(pr, li);
                const bool ffn = pr.cls == ProjectionClass::GateUp || pr.cls == ProjectionClass::Down;
                for (std::size_t i = 0; i < pr.parts.size(); ++i) {
                    const std::size_t b = matrix_bytes(pr.parts[i]->weight);
                    if (ffn) {
                        (host[i] ? host_f : dev_f) += b;
                        (host[i] ? f_host : f_dev) = true;
                    } else if (layers[li].full) {
                        (host[i] ? host_g : dev_g) += b;
                        (host[i] ? a_host : a_dev) = true;
                    } else {
                        (host[i] ? host_s : dev_s) += b;
                        (host[i] ? a_host : a_dev) = true;
                    }
                }
                const Route* r = route_of(pr.key);
                if (r != nullptr && !r->all_host) { ++mixed; }
            }
            attention_map += a_host ? (a_dev ? 'm' : 'H') : (layers[li].full ? 'G' : 'D');
            ffn_map += f_host ? (f_dev ? 'm' : 'H') : 'D';
        }
        const auto mib = [](std::size_t b) { return double(b) / double(1 << 20); };
        std::fprintf(stderr,
                     "muse placement: attention global device %.1f MiB host %.1f MiB | sliding "
                     "device %.1f MiB host %.1f MiB | FFN device %.1f MiB host %.1f MiB | mixed "
                     "projections %d\n",
                     mib(dev_g), mib(host_g), mib(dev_s), mib(host_s), mib(dev_f), mib(host_f),
                     mixed);
        std::fprintf(stderr, "muse placement: attention by layer %s (G/D device, H host, m mixed)\n",
                     attention_map.c_str());
        std::fprintf(stderr, "muse placement: FFN       by layer %s\n", ffn_map.c_str());
        std::fprintf(stderr,
                     "muse placement: host projections %zu on %s; prompt passes of %d+ rows %s "
                     "(ring %zu MiB, %zu matrices)\n",
                     placement_routes.size(), host_rows ? "CPU HostRows" : "the GPU over the bus",
                     stream_rows, stream_units.empty() ? "DO NOT STREAM" : "stream",
                     ring_bytes >> 20, stream_units.size());
    }

    void log_routes() const {
        if (placement_routes.empty()) { return; }
        std::fprintf(stderr, "muse routes:");
        for (std::size_t c = 0; c < route_calls.size(); ++c) {
            std::fprintf(stderr, " %s cpu %llu streamed %llu gpu-mapped %llu;",
                         class_name(ProjectionClass(c)),
                         static_cast<unsigned long long>(route_calls[c][0]),
                         static_cast<unsigned long long>(route_calls[c][1]),
                         static_cast<unsigned long long>(route_calls[c][2]));
        }
        std::fprintf(stderr, " streamed %.2f GiB, ring restarts %llu\n",
                     double(streamed_bytes) / double(1ULL << 30),
                     static_cast<unsigned long long>(ring_restarts));
    }

    void draft_head(const Tensor& x, Tensor& logits, WorkspaceArena& work, cudaStream_t on) {
        if (head.scaled_hadamard.input) {
            ops::detail::scaled_project(head.weight, head.scaled_hadamard,
                                        static_cast<const __nv_bfloat16*>(x.data), x.ne[1],
                                        static_cast<float*>(logits.data), logits.ne[0], work, on);
        } else {
            ops::linear(x, head.weight, logits, head.policy, work, on);
        }
    }

    // out FP32 [T][N] = w x for BF16 rows x [T][K].
    void project(const __nv_bfloat16* x, const ops::SingleProjectionWeight& w, float* out, int t,
                 bool gemv_order = false) {
        if (const Route* r = route_of(&w)) {
            return routed(x, std::span<const ops::SingleProjectionWeight>(&w, 1), w.weight.n, *r,
                          out, t);
        }
        if (w.scaled_hadamard.input) {
            return ops::detail::scaled_project(w.weight, w.scaled_hadamard, x, t, out, w.weight.n,
                                               *workspace, stream);
        }
        const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {w.weight.k, t});
        Tensor o(out, DType::FP32, {w.weight.n, t});
        if (gemv_order && t > 1) {
            return ops::nvfp4_decode_rows(in, w.weight, o, stream);
        }
        const ops::LinearPolicy policy =
            int8_core_pass() && &w != &head ? int8_core_policy(w) : w.policy;
        ops::linear(in, w.weight, o, policy, *workspace, stream);
    }

    // The same of a joint projection: its parts' rows one after the other, the activation quantized
    // once for all of a GGUF's or of the STQ ones. A part of a release's format beside STQ ones is a
    // product of its own.
    void project(const __nv_bfloat16* x, const JointProjection& w, float* out, int t,
                 bool gemv_order = false) {
        if (const Route* r = route_of(&w)) { return routed(x, w.parts, w.rows, *r, out, t); }
        if (w.parts.size() == 1) { return project(x, w.parts.front(), out, t, gemv_order); }
        if (w.parts.front().scaled_hadamard.input) {
            // Even Q, K, V and gate use different channel vectors. Each reads the original x.
            for (const auto& part : w.parts) {
                ops::detail::scaled_project(part.weight, part.scaled_hadamard, x, t, out, w.rows,
                                            *workspace, stream);
                out += part.weight.n;
            }
            return;
        }
        const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {w.parts.front().weight.k, t});
        std::vector<ops::detail::GgufProduct> products;
        std::int32_t row = 0;
        for (const auto& part : w.parts) {
            const std::int32_t n = part.weight.n;
            if (ops::detail::block_product_format(part.weight.qtype)) {
                ops::detail::GgufProduct& product = products.emplace_back();
                product.weight                    = &part.weight;
                product.row                       = row;
                product.f32                       = out;
                product.f32_rows                  = w.rows;
            } else {
                auto scope = workspace->scope();
                auto* rows =
                    static_cast<float*>(workspace->alloc_bytes(std::size_t(n) * t * 4).data);
                project(x, part, rows, t, gemv_order);
                CUDA_CHECK(cudaMemcpy2DAsync(out + row, std::size_t(w.rows) * 4, rows,
                                             std::size_t(n) * 4, std::size_t(n) * 4, std::size_t(t),
                                             cudaMemcpyDeviceToDevice, stream));
            }
            row += n;
        }
        ops::detail::gguf_project(in, products, *workspace, stream);
    }

    // A block matrix's int8 form for one prompt pass (fast_prefill); empty where the matrix keeps
    // its own route, as in a narrow pass: the form is written once a pass whatever its rows
    // (docs/muse-glimmer.md#fast-prefill).
    using Int8Matrix = std::optional<ops::detail::CublasInt8Matrix>;

    // Room for the form of w, which its first product writes. Another Engine's start may install a
    // profile that this one's plan did not see: without the room the matrix keeps its own route.
    [[nodiscard]] Int8Matrix int8_matrix(const ops::SingleProjectionWeight& w) {
        if (!takes_int8(w, prompt_rows, prompt_rows) ||
            !ops::detail::nvfp4_cublas_int8_fits(*workspace, w.weight.n, w.weight.k, prompt_rows)) {
            return {};
        }
        return ops::detail::nvfp4_cublas_matrix(w.weight, *workspace);
    }

    [[nodiscard]] Int8Matrix int8_matrix(const JointProjection& w) {
        return w.parts.size() == 1 ? int8_matrix(w.parts.front()) : Int8Matrix{};
    }

    // The same product on that form if the pass has it.
    template <class Matrix>
    void project(const __nv_bfloat16* x, const Matrix& w, Int8Matrix& int8, float* out, int t,
                 bool gemv_order = false) {
        if (!int8) { return project(x, w, out, t, gemv_order); }
        const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {int8->source->k, t});
        if (!int8->written) { ops::detail::nvfp4_cublas_write(*int8, in, stream); }
        ops::detail::nvfp4_cublas_multiply(*int8, in, out, *workspace, stream);
    }

    // The attention sublayer's output y (FP32 [T][H]) into the residual: the ablation, the post
    // norm, and the MLP's normalized input. The rows start at row `row` of the pass.
    void attention_tail(const LayerPlan& p, float* h, const float* y, int t,
                        __nv_bfloat16* mlp_x, int row = 0) {
        kernels::TailArgs a;
        a.h         = h;
        a.y         = y;
        a.hidden    = hidden;
        a.tokens    = t;
        a.lora           = p.attention_lora;
        a.lora.sequences = sequences_from(row);
        a.direction = p.attention_direction;
        a.strength  = p.attention_strength;
        a.post_norm = p.post_attention_norm;
        a.post_eps  = post_eps;
        a.next_norm = p.ffn_norm;
        a.next_eps  = eps;
        a.next_out  = mlp_x;
        kernels::tail(a, stream);
    }

    // Row `row`'s sequence and those after it (null: none staged).
    [[nodiscard]] const std::int32_t* sequences_from(int row) const {
        const auto* first = static_cast<const std::int32_t*>(d_sequences.p);
        return first == nullptr ? nullptr : first + row;
    }

    // Whether some prompt pass of first..last rows multiplies block projection w by BF16 rows
    // through cuBLAS. Where fast_prefill gives the pass an int8 form of the matrix, that form goes
    // first, and fast_prefill_int8_cores takes such passes to the int8 tensor cores.
    [[nodiscard]] bool exact_rows(const ops::SingleProjectionWeight& w, int first, int last) const {
        return cublas_slabs && !(options.fast_prefill_int8_cores && takes_nvfp4_int8(w)) &&
               takes_exact_cublas(w, first, last);
    }

    // The same for the gate and up matrix, which mlp_middle takes by slabs of rows.
    [[nodiscard]] bool exact_middle(const JointProjection& w, int first, int last) const {
        return w.parts.size() == 1 && width % 128 == 0 && exact_rows(w.parts.front(), first, last);
    }

    // The gate rows a pass of t rows takes at a time there, with as many up rows: whole 128-row
    // tiles in the plane of kMlpRows tokens.
    [[nodiscard]] int exact_slab(int t) const {
        const auto rows = std::int64_t(std::min(t, kMlpRows)) * width / t / 128 * 128;
        return std::clamp(int(rows), 128, width);
    }

    static void add_rows(WeightSpans& spans, const ops::SingleProjectionWeight& w) {
        spans.add_payload(w.weight);
    }

    static void add_rows(WeightSpans& spans, const JointProjection& w) {
        for (const auto& part : w.parts) { spans.add_payload(part.weight); }
    }

    // A narrow decode call's read-ahead in block li: at its start the weights behind the QKV and
    // gate product, and once the [gate; up] product is issued those of the down product and of the
    // next block (behind the last one the head's).
    void read_attention_ahead(std::size_t li) {
        WeightSpans spans;
        add_rows(spans, layers[li].output);
        add_rows(spans, layers[li].gate_up);
        ahead->launch(spans, stream);
    }

    void read_down_ahead(std::size_t li) {
        WeightSpans spans;
        add_rows(spans, layers[li].down);
        if (li + 1 < layers.size()) {
            add_rows(spans, layers[li + 1].qkvg);
        } else {
            add_rows(spans, head);
        }
        ahead->launch(spans, stream);
    }

    // The MLP's middle rows of rows mlp_x into `mid`, BF16 [T][width] for the down product: its
    // [gate; up] product in planes of kMlpRows tokens and SwiGLU. A packed down
    // product consumes the smaller Q8_1 plane directly in this same storage.
    void mlp_middle(const LayerPlan& p, const __nv_bfloat16* mlp_x, int t, Int8Matrix& int8,
                    __nv_bfloat16* mid, bool gemv_order, bool pack = false) {
        auto scope     = workspace->scope();
        const int rows = std::min(t, kMlpRows);
        auto* gate_up  = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(rows) * 2 * width * 4).data);
        const Tensor in(const_cast<__nv_bfloat16*>(mlp_x), DType::BF16, {hidden, t});
        const int slab = exact_slab(t);
        if (!int8 && !gemv_order && exact_middle(p.gate_up, t, t) &&
            ops::detail::nvfp4_cublas_exact_fits(*workspace, slab, hidden)) {
            // Every token against a slab of gate rows and the same up rows: a plane of tokens would
            // widen the whole matrix again.
            const Weight& w = p.gate_up.parts.front().weight;
            for (int row = 0; row < width; row += slab) {
                const int n = std::min(slab, width - row);
                ops::detail::nvfp4_cublas_exact(in, w, row, n, gate_up, DType::FP32, 2 * n,
                                                *workspace, stream);
                ops::detail::nvfp4_cublas_exact(in, w, width + row, n, gate_up + n, DType::FP32,
                                                2 * n, *workspace, stream);
                kernels::swiglu(gate_up, t, n, mid + row, width, stream);
            }
            return;
        }
        if (int8 && !int8->written) { // by every row, not by the first plane's
            ops::detail::nvfp4_cublas_write(*int8, in, stream);
        }
        for (int at = 0; at < t; at += kMlpRows) {
            const int n = std::min(kMlpRows, t - at);
            project(mlp_x + std::int64_t(at) * hidden, p.gate_up, int8, gate_up, n, gemv_order);
            if (pack) { return kernels::swiglu_q8(gate_up, n, width, mid, stream); }
            kernels::swiglu(gate_up, n, width, mid + std::int64_t(at) * width, width, stream);
        }
    }

    // The MLP's output y of rows [row, row + t) of the pass into their residual h, and block
    // `li + 1`'s normalized input (`next_out`), or after the last block the final-normed rows
    // (into `final_f32` too, when the drafter reads them).
    void mlp_tail(std::size_t li, float* h, const float* y, int t, __nv_bfloat16* next_out,
                  float* final_f32, int row = 0) {
        const LayerPlan& p = layers[li];
        const bool last    = li + 1 == layers.size();
        kernels::TailArgs a;
        a.h         = h;
        a.y         = y;
        a.hidden    = hidden;
        a.tokens    = t;
        a.lora           = p.mlp_lora;
        a.lora.sequences = sequences_from(row);
        a.direction = p.mlp_direction;
        a.strength  = p.mlp_strength;
        a.post_norm = p.post_ffn_norm;
        a.post_eps  = post_eps;
        a.next_norm = last ? final_norm : layers[li + 1].input_norm;
        a.next_eps  = eps;
        a.next_out  = next_out;
        a.next_f32  = last ? final_f32 : nullptr;
        kernels::tail(a, stream);
    }

    // Takes back run `index` of the MLP exchange under way, if any, into its rows' residual and
    // next input.
    void settle_run(std::size_t index) {
        if (piped.block < 0) { return; }
        const RowRun& run     = piped.runs[index];
        const std::int64_t at = std::int64_t(run.row) * hidden;
        team->take_back(rank, index);
        mlp_tail(std::size_t(piped.block), piped.h + at, piped.y + at, run.rows, piped.x + at,
                 piped.final_f32 == nullptr ? nullptr : piped.final_f32 + at, run.row);
    }

    // Every run of it.
    void settle() {
        if (piped.block < 0) { return; }
        for (std::size_t i = 0; i < piped.runs.size(); ++i) { settle_run(i); }
        piped.block = -1;
    }

    // Sends run `index` of the partial off on the side streams.
    void cross_run(std::size_t index, std::size_t contributors) {
        const RowRun& run     = piped.runs[index];
        const std::int64_t at = std::int64_t(run.row) * hidden;
        team->exchange_piece(rank, {.index = index, .offset = at}, piped.y + at,
                             std::int64_t(run.rows) * hidden, contributors, partials,
                             index + 1 == piped.runs.size());
    }

    // The o-projection of run `index`'s gated attention rows (`gated`: the pass's; null past the KV
    // heads), sent off.
    void cross_attention(const LayerPlan& p, const __nv_bfloat16* gated, std::size_t index,
                         Int8Matrix& int8) {
        const RowRun& run = piped.runs[index];
        if (gated != nullptr) {
            project(gated + std::int64_t(run.row) * query_heads * head_dim, p.output, int8,
                    team->partial(rank) + std::int64_t(run.row) * hidden, run.rows);
        }
        cross_run(index, attending);
    }

    // A block's rest in runs of rows, from the attention's exchange up to the MLP's. The first
    // run's rows write the matrices' int8 forms for the others too.
    void piped_rest(std::size_t li, __nv_bfloat16* mlp_x) {
        const LayerPlan& p = layers[li];
        auto matrices      = workspace->scope();
        auto gate_up       = int8_matrix(p.gate_up);
        auto down          = int8_matrix(p.down);
        for (std::size_t i = 0; i < piped.runs.size(); ++i) {
            const RowRun& run     = piped.runs[i];
            const std::int64_t at = std::int64_t(run.row) * hidden;
            team->take_back(rank, i);
            attention_tail(p, piped.h + at, piped.y + at, run.rows, mlp_x + at, run.row);
            {
                auto scope = workspace->scope();
                auto* mid  = static_cast<__nv_bfloat16*>(
                    workspace->alloc_bytes(std::size_t(run.rows) * width * 2).data);
                mlp_middle(p, mlp_x + at, run.rows, gate_up, mid, false);
                project(mid, p.down, down, team->partial(rank) + at, run.rows);
            }
            cross_run(i, team->ranks());
        }
        piped.block = std::ptrdiff_t(li);
    }

    // The o-projection of the gated attention rows (BF16 [T][Hq D]) and the block's rest: the MLP
    // and the next block's input (x; after the last block the final-normed rows, and into
    // final_f32 when the drafter reads them). A rank past the KV heads has no rows (`gated` null)
    // and adds nothing to the sum of the attending ranks' partials.
    void block_rest(std::size_t li, float* h, const __nv_bfloat16* gated, int t, __nv_bfloat16* x,
                    __nv_bfloat16* mlp_x, float* final_f32, bool gemv_order = false) {
        const LayerPlan& p = layers[li];
        {
            auto scope  = workspace->scope();
            auto output = kv_heads > 0 ? int8_matrix(p.output) : Int8Matrix{};
            auto* y = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
            if (team != nullptr) {
                if (kv_heads > 0) { project(gated, p.output, output, team->partial(rank), t); }
                team->exchange(rank, y, std::int64_t(t) * hidden, attending, partials);
            } else {
                project(gated, p.output, output, y, t, gemv_order);
                release_projection(&p.output);
            }
            attention_tail(p, h, y, t, mlp_x);
        }
        auto scope = workspace->scope();
        auto* mid =
            static_cast<__nv_bfloat16*>(workspace->alloc_bytes(std::size_t(t) * width * 2).data);
        const Route* packed = packed_down(p, t);
        {
            auto matrix  = workspace->scope();
            auto gate_up = int8_matrix(p.gate_up);
            mlp_middle(p, mlp_x, t, gate_up, mid, gemv_order, packed != nullptr);
            release_projection(&p.gate_up);
        }
        if (reads_ahead) { read_down_ahead(li); }
        auto down = int8_matrix(p.down);
        auto* y = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
        if (team != nullptr) {
            // Every rank's partial of its run of the middle rows, summed in FP32 into y.
            project(mid, p.down, down, team->partial(rank), t);
            team->exchange(rank, y, std::int64_t(t) * hidden, team->ranks(), partials);
        } else {
            if (packed) { uniform_product(*packed, mid, y, t); }
            else { project(mid, p.down, down, y, t, gemv_order); }
            release_projection(&p.down);
        }
        mlp_tail(li, h, y, t, x, final_f32);
    }

    // The head of `rows` final-normed rows x into logits_bf16 columns [first, first + rows), on
    // rank 0: with a divided head every rank calls it and sends rank 0 its rows' capped logits.
    void head_logits(const __nv_bfloat16* rows_x, int rows, int first, bool gemv_order = false) {
        if (head_rows == 0) { return; }
        for (int at = 0; at < rows; at += kHeadRows) {
            const int n = std::min(kHeadRows, rows - at);
            auto scope  = workspace->scope();
            auto* plane =
                static_cast<float*>(workspace->alloc_bytes(std::size_t(n) * head_rows * 4).data);
            project(rows_x + std::int64_t(at) * hidden, head, plane, n, gemv_order);
            const std::size_t bytes = std::size_t(n) * head_valid * sizeof(__nv_bfloat16);
            auto* out               = static_cast<__nv_bfloat16*>(
                root() ? static_cast<void*>(static_cast<__nv_bfloat16*>(logits_bf16.p) +
                                            std::int64_t(first + at) * vocab)
                       : workspace->alloc_bytes(bytes).data);
            kernels::softcap(plane, head_rows, head_valid, n, multiplier, cap, out,
                             root() ? vocab : head_valid, stream);
            if (model.head_divided()) { gather_logits(out, n, root() ? 0 : bytes); }
        }
    }

    // `n` columns of every other rank's capped logits (`bytes` at `out`, column after column)
    // beside rank 0's own rows in the columns at its `out`.
    void gather_logits(__nv_bfloat16* out, int n, std::size_t bytes) {
        // A rank's scored rows; padding rows cross nowhere.
        const auto valid = [&](std::size_t r) {
            const auto end = std::min<std::uint64_t>(model.share(r).head_end, std::uint64_t(vocab));
            return std::size_t(end - std::min<std::uint64_t>(model.share(r).head_begin, end));
        };
        std::vector<void*> into(team->ranks());
        for (std::size_t r = 1; root() && r < into.size(); ++r) {
            into[r] = workspace->alloc_bytes(std::max<std::size_t>(n * valid(r) * 2, 1)).data;
        }
        team->gather(rank, out, bytes, into);
        for (std::size_t r = 1; root() && r < into.size(); ++r) {
            const std::size_t row = valid(r) * sizeof(__nv_bfloat16);
            if (row == 0) { continue; }
            CUDA_CHECK(cudaMemcpy2DAsync(out + model.share(r).head_begin,
                                         std::size_t(vocab) * sizeof(__nv_bfloat16), into[r], row,
                                         row, std::size_t(n), cudaMemcpyDeviceToDevice, stream));
        }
    }

    // ---- Prompt chunks ----------------------------------------------------------------------------

    // One sequence's rows in a prompt pass: its first position, its first row and its rows in the
    // pass, the logit rows its last rows leave, and (set by pass()) its full-attention slots and
    // where its rows of the full-attention mask begin, in halves.
    struct PassPiece {
        std::uint32_t sequence = 0;
        std::uint32_t first    = 0;
        int row                = 0;
        int t                  = 0;
        int logit_rows         = 0;
        int full_slots         = 0;
        std::size_t mask_at    = 0;
        std::uint32_t state_at = 0;
    };

    // Inkling2's forward_span schedule for the single-rank GGUF path. Each projection
    // visits the chunks in sequence order before advancing to the next projection. A
    // chunk keeps its own FP32 residual and one reusable BF16 plane. The latter carries
    // x -> gated -> mlp_x -> mid -> x, never overwritten until its product has read it.
    // kMlpRows must cover the whole chunk for this aliasing to be valid.
    [[nodiscard]] bool can_span() const noexcept {
        return team == nullptr && options.sequences == 1 && gguf_text_blocks &&
               !stream_units.empty() && int(options.prefill_chunk) >= stream_rows &&
               options.prefill_chunk <= kMlpRows && width >= std::max(hidden, query_heads * head_dim) &&
               !options.lora && !receives_media && !final_tap &&
               !m1_prompt_order && !options.fast_prefill && !options.fast_prefill_int8_cores;
    }

    [[nodiscard]] std::size_t span_capacity() const noexcept {
        return std::max(loan_bytes, head_alias_bytes);
    }

    [[nodiscard]] std::size_t span_bytes(std::size_t rows, std::size_t tapped) const noexcept {
        return round_up(rows * hidden * 4, kAlign) + round_up(rows * width * 2, kAlign) +
               round_up(rows * 4, kAlign) +
               (spine ? round_up(tapped * spine->taps() * hidden * 2, kAlign) : 0);
    }

    [[nodiscard]] std::uint32_t prompt_step() const noexcept {
        const std::uint32_t c = options.prefill_chunk;
        const std::size_t cap_bytes = span_capacity();
        if (!can_span() || cap_bytes == 0) { return c; }
        // A chunk boundary remains a legal stopping point after the page pool takes
        // back some of the loan. Size the public step for the full DFlash2 window.
        const std::size_t rows = cap_bytes / (std::size_t(hidden) * 4 + width * 2 + 4);
        std::size_t n = std::min<std::size_t>(options.max_context, rows / c * c);
        while (n > c && span_bytes(n, std::min<std::size_t>(tap_window, n)) > cap_bytes) {
            n -= c;
        }
        return std::max(c, std::uint32_t(n));
    }

    struct SpanChunk {
        PassPiece piece;
        float* h = nullptr;
        __nv_bfloat16* x = nullptr;
        const std::int32_t* pos = nullptr;
        __nv_bfloat16* taps = nullptr;
        const Route* packed = nullptr;
        int tap_from = 0;
        bool finished = true;
    };

    // A tap in the same BF16 format as Runtime::store_tap. Keep only the target rows
    // still visible to the drafter at the next checkpoint. Runtime's ordinary feature
    // buffer and commit widths are unchanged.
    void span_tap(const SpanChunk& call, int tap) {
        const int count = call.piece.t - call.tap_from;
        if (tap < 0 || count == 0) { return; }
        const Tensor src(call.h + std::size_t(call.tap_from) * hidden, DType::FP32, {hidden, count});
        Tensor dst(call.taps + std::size_t(tap) * count * hidden, DType::BF16, {hidden, count});
        ops::cast_fp32_to_bf16(src, dst, stream);
    }

    void commit_span(const SpanChunk& call) {
        const int count = call.piece.t - call.tap_from;
        if (!spine || count == 0) { return; }
        for (std::uint32_t i = 0; i < spine->taps(); ++i) {
            const Tensor rows(call.taps + std::size_t(i) * count * hidden,
                              DType::BF16, {hidden, count});
            spine->store_tap(i, rows, 0, stream);
        }
        spine->commit(spine->lane(call.piece.sequence), call.piece.first + call.tap_from, 0,
                      std::uint32_t(count), stream);
    }

    void forward_span(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                      std::uint32_t logit_rows, std::uint32_t state_at, const ScoreRows& score,
                      DeviceSpan storage, std::uint32_t checkpoint = 0, bool alias_head = false) {
        const int n = int(tokens.size()), c = int(options.prefill_chunk);
        const auto start = positions[sequence];
        const auto end = start + std::uint32_t(n);
        const auto state = state_at == 0 ? end : std::max(state_at, end);
        const auto first_tap = spine ? std::int64_t(checkpoint ? checkpoint : state) - tap_window
                                     : std::int64_t(end);
        DeviceArena arena(storage);
        auto* h = static_cast<float*>(arena.alloc_bytes(std::size_t(n) * hidden * 4).data);
        auto* x = static_cast<__nv_bfloat16*>(arena.alloc_bytes(std::size_t(n) * width * 2).data);
        auto* d_pos = static_cast<std::int32_t*>(arena.alloc_bytes(std::size_t(n) * 4).data);
        std::vector<SpanChunk> calls;
        calls.reserve(std::size_t((n + c - 1) / c) + 1);
        workspace->reset();
        piped = {};
        if (kv.quantized()) { prepare_full_stage_kv(); }
        const StreamPass streamed(*this, c);
        for (int row = 0; row < n;) {
            auto& call = calls.emplace_back();
            auto& pc = call.piece;
            pc.sequence = sequence;
            pc.first = start + std::uint32_t(row);
            const auto stop = pc.first < checkpoint ? checkpoint : end;
            pc.t = std::min(c, int(stop - pc.first));
            pc.logit_rows = row + pc.t == n ? int(logit_rows) : 0;
            pc.full_slots = int(round_up(pc.first + std::uint32_t(pc.t), 256));
            call.h = h + std::size_t(row) * hidden;
            call.x = x + std::size_t(row) * width;
            call.pos = d_pos + row;
            call.tap_from = int(std::clamp<std::int64_t>(first_tap - pc.first, 0, pc.t));
            if (call.tap_from < pc.t) {
                call.taps = static_cast<__nv_bfloat16*>(arena.alloc_bytes(
                    std::size_t(pc.t - call.tap_from) * spine->taps() * hidden * 2, 2).data);
            }
            stage(tokens.subspan(std::size_t(row), std::size_t(pc.t)), {}, {});
            Tensor pos(d_pos + row, DType::I32, {pc.t});
            ops::fill_i32_positions(pos, int(pc.first), stream);
            embed(pc.t, call.h);
            kernels::rms_norm(call.h, layers.front().input_norm, hidden, pc.t, eps,
                              call.x, nullptr, stream);
            row += pc.t;
        }
        // Preserve each chunk's original matrix/vector arithmetic, even a narrow tail.
        // For a host projection the latter is the same one-column order as HostRows.
        const auto visit = [&](const void* key, auto&& run) {
            for (auto& call : calls) {
                if (!call.finished) { continue; }
                const int t = call.piece.t;
                const PromptRoutes routes(*this, t);
                const ops::detail::GgufColumnsAlone alone(
                    t < stream_rows && std::getenv("NINFER_NO_ALONE") == nullptr);
                auto scope = workspace->scope();
                run(call, t);
            }
            release_projection(key);
        };
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const auto& p = layers[li];
            visit(&p.qkvg, [&](SpanChunk& call, int t) {
                const auto& pc = call.piece;
                const bool seals = p.full && kv.sealed();
                __half* mask = nullptr;
                Windows windows{};
                if (!seals) {
                    // One mask and its windows at a time. The mask still ends at THIS
                    // chunk's rounded prefix. Sliding layers advance their own rings in order.
                    const int slots = p.full ? pc.full_slots : prefill_ring;
                    mask = static_cast<__half*>(p.full ? mask_full.p :
                        workspace->alloc_bytes(std::size_t(t) * slots * 2).data);
                    kernels::build_mask(mask, t, slots, int(pc.first), p.full ? 0 : prefill_ring,
                                        p.full ? 0 : window, stream, nullptr, 0);
                    auto* ranges = static_cast<int*>(workspace->alloc_bytes(std::size_t(t) * 8).data);
                    gguf::flash_attention_windows(head_dim, mask, slots, t, slots, ranges, stream);
                    windows = {ranges, ranges};
                }
                const bool kv_only = !pc.logit_rows && !score.before(pc.first - start + t);
                call.finished = run_block(li, {&pc, 1}, t, call.h, call.x, nullptr, nullptr,
                                          mask, mask, windows, t, call.pos, kv_only, false,
                                          {}, 0, 0, 0, call.x);
                // Snapshot this layer's sliding rows before the second step can
                // overwrite them. Full-attention positions stay in place.
                if (pc.first + t == checkpoint) { copy_layer_rings(p, sequence, true); }
            });
            visit(&p.output, [&](SpanChunk& call, int t) {
                auto* y = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
                project(call.x, p.output, y, t);
                attention_tail(p, call.h, y, t, call.x);
            });
            visit(&p.gate_up, [&](SpanChunk& call, int t) {
                Int8Matrix none;
                call.packed = packed_down(p, t);
                mlp_middle(p, call.x, t, none, call.x, false, call.packed != nullptr);
            });
            visit(&p.down, [&](SpanChunk& call, int t) {
                auto* y = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
                if (call.packed) { uniform_product(*call.packed, call.x, y, t); }
                else { project(call.x, p.down, y, t); }
                mlp_tail(li, call.h, y, t, call.x, nullptr);
                if (spine) { span_tap(call, spine_tap_after[li]); }
            });
        }
        streamed.finish();
        if (alias_head) {
            // First consume all taps and copy the final logit hidden rows into workspace (outside
            // head.weight.qdata), then restore output_head from pinned backup before head_logits().
            auto scope = workspace->scope();
            __nv_bfloat16* saved_x = nullptr;
            int saved_rows = 0;
            for (const auto& call : calls) {
                commit_span(call);
                const auto& pc = call.piece;
                if (spine && pc.first + pc.t == checkpoint) {
                    spine->copy_lane(spine->lane(sequence), spine->lane(sequence, 1), stream);
                }
                if (pc.logit_rows) {
                    saved_rows = pc.logit_rows;
                    const std::size_t b = std::size_t(saved_rows) * hidden * 2;
                    saved_x = static_cast<__nv_bfloat16*>(workspace->alloc_bytes(b).data);
                    CUDA_CHECK(cudaMemcpyAsync(saved_x,
                                               call.x + std::size_t(pc.t - saved_rows) * hidden, b,
                                               cudaMemcpyDeviceToDevice, stream));
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(head.weight.qdata), head_backup->data(),
                                       head_alias_bytes, cudaMemcpyHostToDevice, stream));
            if (saved_rows > 0) { head_logits(saved_x, saved_rows, 0); }
        } else {
            for (const auto& call : calls) {
                commit_span(call);
                const auto& pc = call.piece;
                if (spine && pc.first + pc.t == checkpoint) {
                    spine->copy_lane(spine->lane(sequence), spine->lane(sequence, 1), stream);
                }
                if (pc.logit_rows) {
                    head_logits(call.x + std::size_t(pc.t - pc.logit_rows) * hidden, pc.logit_rows, 0);
                }
                for (int at = 0; score.take && at < pc.t; at += int(kMaxLogitRows)) {
                    const int rows = std::min(int(kMaxLogitRows), pc.t - at);
                    const std::size_t base = pc.first - start + at;
                    if (!score.before(base + rows)) { continue; }
                    head_logits(call.x + std::size_t(at) * hidden, rows, 0);
                    score.hand(base, row_logits(std::size_t(rows)));
                }
            }
        }
        positions[sequence] = ring_floor[sequence] = end;
    }

    // Mistral 5's fixed-address tail loan. Refill only the overlapping bytes
    // in stream order; CUDA graphs keep their original pointers.
    void borrowed_span(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, std::uint32_t state_at, std::size_t bytes,
                       std::uint32_t checkpoint = 0) {
        loan_keep = loan_bytes - bytes;
        auto* base = static_cast<std::byte*>(loan->data());
        try {
            forward_span(sequence, tokens, logit_rows, state_at, {}, {base + loan_keep, bytes},
                         checkpoint);
            for (const StreamUnit& u : stream_units) {
                const auto found = loaned.find(u.host);
                if (found == loaned.end()) { continue; }
                const auto* v = host_rows->transport(u.host, true);
                const auto size = v ? v->data.size() : u.bytes;
                if (found->second + size <= loan_keep) { continue; }
                const auto skip = std::max(loan_keep, found->second) - found->second;
                CUDA_CHECK(cudaMemcpyAsync(base + found->second + skip,
                                           static_cast<const std::byte*>(resident_source(u.host)) + skip,
                                           size - skip, cudaMemcpyHostToDevice, stream));
            }
            loan_keep = loan_bytes;
        } catch (...) {
            release_loan();
            throw;
        }
    }

    void head_aliased_span(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                           std::uint32_t logit_rows, std::uint32_t state_at, std::size_t bytes,
                           std::uint32_t checkpoint = 0) {
        try {
            forward_span(sequence, tokens, logit_rows, state_at, {},
                         {const_cast<void*>(head.weight.qdata), bytes}, checkpoint, true);
        } catch (...) {
            cudaMemcpy(const_cast<void*>(head.weight.qdata), head_backup->data(), head_alias_bytes,
                       cudaMemcpyHostToDevice);
            throw;
        }
    }

    // Glimmer's existing snapshot split across layer boundaries, as in the
    // per-span checkpoint schedule of Sluice (1f8c3db). Each side keeps its
    // own original 512-row chunk boundaries, even the final template closure.
    bool forward_checkpoint(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                            std::uint32_t first, bool logits, SequenceSnapshot& at) {
        if (!can_span() || span_capacity() == 0 || !options.checkpoints ||
            first < std::uint32_t(stream_rows) || first >= tokens.size() ||
            tokens.size() > options.max_context - positions.at(sequence)) {
            return false;
        }
        const auto split = positions[sequence] + first;
        const auto end = positions[sequence] + std::uint32_t(tokens.size());
        const auto taps = std::min<std::size_t>(first, tap_window) + tokens.size() - first;
        const auto bytes = span_bytes(tokens.size(), taps);
        if (bytes > span_capacity()) { return false; }
        back(sequence, end);
        if (bytes <= head_alias_bytes) {
            head_aliased_span(sequence, tokens, logits ? 1 : 0, end, bytes, split);
        } else if (bytes <= loan_bytes) {
            borrowed_span(sequence, tokens, logits ? 1 : 0, end, bytes, split);
        } else {
            return false;
        }
        at.position = split;
        at.lora = lora_keys[sequence];
        return true;
    }

    void span_or_chunks(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                        std::uint32_t logit_rows, std::uint32_t state_at) {
        const std::size_t c = options.prefill_chunk;
        const std::uint32_t start = positions.at(sequence);
        if (tokens.size() > options.max_context - start ||
            logit_rows > std::min<std::size_t>((tokens.size() - 1) % c + 1, kMaxLogitRows)) {
            throw std::invalid_argument("muse_glimmer forward: invalid prompt span");
        }
        const auto end = start + std::uint32_t(tokens.size());
        if (state_at == 0) { state_at = end; }
        back(sequence, end);
        for (std::size_t at = 0; at < tokens.size();) {
            const auto n = std::min<std::size_t>(prompt_step(), tokens.size() - at);
            const auto part = tokens.subspan(at, n);
            const auto leave = at + n == tokens.size() ? logit_rows : 0;
            if (n <= c) {
                forward(sequence, part, leave, {}, 0, state_at);
            } else {
                const auto tapped = std::clamp<std::int64_t>(
                    std::int64_t(start + at + n) + tap_window - state_at, 0, std::int64_t(n));
                const auto bytes = span_bytes(n, std::size_t(tapped));
                if (bytes <= head_alias_bytes) {
                    head_aliased_span(sequence, part, leave, state_at, bytes);
                } else if (bytes <= loan_bytes) {
                    borrowed_span(sequence, part, leave, state_at, bytes);
                } else {
                    for (std::size_t j = 0; j < part.size(); j += c) {
                        const auto sub = part.subspan(j, std::min<std::size_t>(c, part.size() - j));
                        forward(sequence, sub, j + sub.size() == part.size() ? leave : 0, {}, 0, state_at);
                    }
                }
            }
            at += n;
        }
    }

    // With `branches` (forward_branches): the chunk is those branches' tokens one after another,
    // each continuing the sequence at its position, and `logit_rows` is their count. With `shared`
    // (forward_prompt_branches) the chunk's first `shared` tokens continue the sequence ahead of
    // the branches, which continue it from there; the sequence keeps those rows and stops there.
    // With `score` (score()) every row's logits go there, and `logit_rows` is zero.
    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows, std::span<const std::uint32_t> branches = {},
                 std::uint32_t shared = 0, std::uint32_t state_at = 0,
                 const ScoreRows* score = nullptr) {
        const int t = int(tokens.size());
        if (tokens.size() > options.prefill_chunk && tokens.size() <= prompt_step() &&
            branches.empty() && score == nullptr && sequence < options.sequences) {
            return span_or_chunks(sequence, tokens, logit_rows, state_at);
        }
        if (sequence >= options.sequences || t <= 0 || std::uint32_t(t) > options.prefill_chunk ||
            logit_rows > std::min<std::uint32_t>(t, kMaxLogitRows) ||
            (logit_rows == 0 && !branches.empty())) {
            throw std::invalid_argument("muse_glimmer forward: invalid call");
        }
        if (!branches.empty() &&
            (logit_rows != branches.size() || shared >= std::uint32_t(t) ||
             std::accumulate(branches.begin(), branches.end(), std::uint64_t{0}) !=
                 std::uint64_t(t) - shared ||
             std::find(branches.begin(), branches.end(), 0U) != branches.end())) {
            throw std::invalid_argument("muse_glimmer forward_branches: invalid branches");
        }
        std::vector<PassPiece> pieces{PassPiece{.sequence   = sequence,
                                                .first      = positions[sequence],
                                                .t          = t,
                                                .logit_rows = int(logit_rows),
                                                .state_at   = state_at}};
        pass(pieces, tokens, branches, shared, score);
    }

    void forward_pieces(std::span<const PromptPiece> in) {
        if (in.empty() || in.size() > options.sequences) {
            throw std::invalid_argument("muse_glimmer forward_pieces: invalid call");
        }
        std::vector<PassPiece> pieces;
        std::vector<std::int32_t> tokens;
        std::vector<char> seen(options.sequences, 0);
        for (const PromptPiece& piece : in) {
            if (piece.sequence >= options.sequences || seen[piece.sequence] != 0 ||
                piece.tokens.empty()) {
                throw std::invalid_argument("muse_glimmer forward_pieces: invalid piece");
            }
            seen[piece.sequence] = 1;
            pieces.push_back(PassPiece{.sequence   = piece.sequence,
                                       .first      = positions[piece.sequence],
                                       .row        = int(tokens.size()),
                                       .t          = int(piece.tokens.size()),
                                       .logit_rows = piece.logits ? 1 : 0});
            tokens.insert(tokens.end(), piece.tokens.begin(), piece.tokens.end());
        }
        if (tokens.size() > options.prefill_chunk) {
            throw std::invalid_argument("muse_glimmer forward_pieces: more tokens than a prompt "
                                        "chunk");
        }
        pass(pieces, tokens, {}, 0);
    }

    // Executor::score: a prompt's own chunks, whose width --fast-prefill goes by. A rank past 0
    // runs the same chunks and reads no logits. A chunk before the first row read only extends the
    // context.
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take) {
        static const LogitRows none = [](std::size_t, const Tensor&) {};
        const ScoreRows rows{.take = root() ? &take : &none, .first = first_row};
        // Scoring without a drafter or a KV pool can borrow spare device memory directly.
        if (!pages && !spine && can_span() && tokens.size() > options.prefill_chunk &&
            sequence < options.sequences && tokens.size() <= options.max_context - positions[sequence]) {
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            const auto bytes = span_bytes(tokens.size(), 0);
            if (bytes + launch_reserve() <= free) {
                DeviceBuffer borrowed(bytes);
                return forward_span(sequence, tokens, 0, 0, rows, {borrowed.p, bytes});
            }
        }
        for (std::size_t at = 0; at < tokens.size(); at += options.prefill_chunk) {
            const auto part = tokens.subspan(
                at, std::min<std::size_t>(options.prefill_chunk, tokens.size() - at));
            const ScoreRows own = rows.from(at);
            forward(sequence, part, 0, {}, 0, 0, own.before(part.size()) ? &own : nullptr);
        }
    }

    // The first `rows` logit rows.
    [[nodiscard]] Tensor row_logits(std::size_t rows) const {
        return Tensor(logits_bf16.p, DType::BF16, {vocab, static_cast<std::int32_t>(rows)});
    }

    // The attention windows of a pass's masks (gguf::flash_attention_windows), each piece's at
    // twice its first row: the sliding ring's and the full-attention prefix's.
    struct Windows {
        int* ring = nullptr;
        int* full = nullptr;
    };

    Windows attention_windows(std::span<const PassPiece> pieces, int t, const __half* mask_ring,
                              const __half* mask_full) {
        Windows w;
        w.ring = static_cast<int*>(workspace->alloc_bytes(std::size_t(t) * 2 * 4).data);
        if (mask_full != nullptr) {
            w.full = static_cast<int*>(workspace->alloc_bytes(std::size_t(t) * 2 * 4).data);
        }
        for (const PassPiece& pc : pieces) {
            gguf::flash_attention_windows(head_dim, mask_ring + std::size_t(pc.row) * prefill_ring,
                                          prefill_ring, pc.t, prefill_ring,
                                          w.ring + 2 * std::size_t(pc.row), stream);
            if (mask_full == nullptr) { continue; }
            gguf::flash_attention_windows(head_dim, mask_full + pc.mask_at, pc.full_slots, pc.t,
                                          pc.full_slots, w.full + 2 * std::size_t(pc.row), stream);
        }
        return w;
    }

    // A prompt piece's rows over its sequence's sealed cache: the rows it keeps in one call, then
    // each branch's in its own, which continues the sequence from them. `out` is null in a pass
    // that stores its rows alone.
    void sealed_piece(const LayerPlan& p, const PassPiece& pc, float* q, __half* k, __half* v,
                      const std::int32_t* d_pos, std::span<const std::uint32_t> branches,
                      std::uint32_t shared, __nv_bfloat16* out) {
        const auto run = [&](int row, int call_width, bool branch) {
            if (call_width == 0) { return; }
            auto call      = sealed_call(q + std::int64_t(row) * query_heads * head_dim,
                                         k + std::int64_t(row) * kv_heads * head_dim,
                                         v + std::int64_t(row) * kv_heads * head_dim, call_width, 1);
            call.positions = d_pos + row;
            call.sequences = static_cast<const std::int32_t*>(d_identity.p) + pc.sequence;
            call.branch    = branch;
            call.out = out == nullptr ? nullptr : out + std::int64_t(row) * query_heads * head_dim;
            const auto layer = sealed_layer(p);
            sealed.attend(layer, call, *workspace, stream);
            if (!branch && call_width <= kPagedKVPageSize) {
                const std::uint32_t first = pc.first + std::uint32_t(row);
                sealed.seal({&layer, 1}, pc.sequence, first, first + std::uint32_t(call_width),
                            stream);
            }
        };
        int row = branches.empty() ? pc.t : int(shared);
        run(0, row, false);
        for (const std::uint32_t branch_width : branches) {
            run(row, int(branch_width), true);
            row += int(branch_width);
        }
    }

    // Block `li` of a prompt pass over the rows of `pieces` (t in all, at h and x), with the masks
    // and positions pass() staged for them: its keys, values and attention piece by piece, then
    // the rest over every row, and the drafter's taps of rows [tap_first, tap_first + tap_rows).
    // False when it was a last full block that only wrote its keys and values (`kv_only`, no
    // logits, and no drafter tap of its output).
    bool run_block(std::size_t li, std::span<const PassPiece> pieces, int t, float* h,
                   __nv_bfloat16* x, __nv_bfloat16* mlp_x, float* final_f32, __half* mask_ring,
                   __half* mask_full, const Windows& windows, int widest,
                   const std::int32_t* d_pos, bool kv_only, bool last_tap,
                   std::span<const std::uint32_t> branches, std::uint32_t shared, int tap_first,
                   int tap_rows, __nv_bfloat16* span_gated = nullptr) {
        const bool branching            = !branches.empty();
        const int q_floats              = query_heads * head_dim;
        const std::int64_t stage_stride = std::int64_t(prefill_ring) * head_dim;
        const LayerPlan& p = layers[li];
        if (kv_heads == 0) {
            // A rank past the KV heads: the block's rest, where the attending ranks run it.
            if (kv_only && p.full && li + 1 == layers.size() && !last_tap) { return false; }
            if (piped.runs.empty()) {
                block_rest(li, h, nullptr, t, x, mlp_x, final_f32);
            } else {
                Int8Matrix none;
                for (std::size_t i = 0; i < piped.runs.size(); ++i) {
                    settle_run(i);
                    cross_attention(p, nullptr, i, none);
                }
                piped_rest(li, mlp_x);
            }
            return true;
        }
        auto layer_scope   = workspace->scope();
        auto* qkvg =
            static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * qkvg_rows * 4).data);
        const auto project_run = [&](std::size_t i, Int8Matrix& int8) {
            const RowRun& run = piped.runs[i];
            settle_run(i);
            project(x + std::int64_t(run.row) * hidden, p.qkvg, int8,
                    qkvg + std::int64_t(run.row) * qkvg_rows, run.rows);
        };
        const auto qkvg_matrix = [&] {
            return options.fast_prefill_attention ? int8_matrix(p.qkvg) : Int8Matrix{};
        };
        auto* q = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * q_floats * 4).data);
        const bool quantized = p.full && kv.quantized();
        const bool seals     = p.full && kv.sealed();
        const bool attends   = !(kv_only && p.full && li + 1 == layers.size() && !last_tap);
        // Runs that attend on their own, so that each one's exchange crosses beside the next's
        // attention.
        const bool runs_attend = !piped.runs.empty() && pieces.size() == 1 && !branching &&
                                 !quantized && !seals && attends;
        if (!runs_attend) {
            auto scope = workspace->scope();
            auto int8  = qkvg_matrix();
            if (piped.runs.empty()) {
                project(x, p.qkvg, int8, qkvg, t);
                if (span_gated == nullptr) { release_projection(&p.qkvg); }
            } else {
                for (std::size_t i = 0; i < piped.runs.size(); ++i) { project_run(i, int8); }
                piped.block = -1;
            }
        }
        float* attn          = nullptr;
        void* fa_space       = nullptr;
        std::size_t fa_bytes = 0;
        // The gated attention rows, BF16; a sealed block attends into them, then gates in place.
        __nv_bfloat16* gated = span_gated;
        // A sealed block's staged rows.
        __half* sealed_rows = nullptr;
        if (attends && gated == nullptr) {
            gated = static_cast<__nv_bfloat16*>(
                workspace->alloc_bytes(std::size_t(t) * q_floats * 2).data);
        }
        if (seals) {
            sealed_rows = static_cast<__half*>(
                workspace->alloc_bytes(std::size_t(t) * 2 * kv_heads * head_dim * sizeof(__half))
                    .data);
        } else if (attends) {
            attn = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * q_floats * 4).data);
            fa_bytes =
                gguf::flash_attention_workspace_bytes(head_dim, query_heads, kv_heads, widest);
            // Pascal's flash attention keeps no stream-k partials: its workspace is empty.
            if (fa_bytes != 0) { fa_space = workspace->alloc_bytes(fa_bytes).data; }
        }
        const auto gate_rows = [&](int row, int rows) {
            kernels::GateArgs g;
            g.attn        = seals ? nullptr : attn + std::int64_t(row) * q_floats;
            g.attn_bf16   = seals ? gated + std::int64_t(row) * q_floats : nullptr;
            g.qkvg        = qkvg + std::int64_t(row) * qkvg_rows;
            g.qkvg_stride = qkvg_rows;
            g.gate        = (query_heads + 2 * kv_heads) * head_dim;
            g.width       = q_floats;
            g.tokens      = rows;
            g.out         = gated + std::int64_t(row) * q_floats;
            kernels::gate(g, stream);
        };
        for (const PassPiece& pc : pieces) {
            const int first = int(pc.first);
            kernels::QkvArgs qa;
            qa.qkvg        = qkvg + std::int64_t(pc.row) * qkvg_rows;
            qa.tokens      = pc.t;
            qa.query_heads = query_heads;
            qa.kv_heads    = kv_heads;
            qa.eps         = eps;
            qa.q_scale     = q_scale;
            qa.positions   = d_pos + pc.row;
            qa.inv_freq    = p.full ? nullptr : static_cast<const float*>(inv_freq.p);
            qa.q_out       = q + std::int64_t(pc.row) * q_floats;
            qa.sequence    = int(pc.sequence);
            qa.slots       = branching ? static_cast<const std::int32_t*>(d_slots.p) : nullptr;
            // A sliding block attends over the staging ring: the window before the piece first
            // comes over from the sequence's ring, the piece's keys land there, and the window
            // that ends the piece goes back. A full block's keys and values land in the
            // sequence's cache, or a quantized one's in the F16 staging, from which they go into
            // its planes.
            const std::int64_t seq_offset =
                quantized ? 0 : std::int64_t(pc.sequence) * p.seq_stride;
            const __half* full_k = quantized ? static_cast<const __half*>(full_stage_k.p)
                                             : static_cast<const __half*>(p.k.p) + seq_offset;
            const __half* full_v = quantized ? static_cast<const __half*>(full_stage_v.p)
                                             : static_cast<const __half*>(p.v.p) + seq_offset;
            if (seals) {
                const std::int64_t kv_floats = std::int64_t(kv_heads) * head_dim;
                __half* k                    = sealed_rows + std::int64_t(pc.row) * kv_floats;
                __half* v                    = k + std::int64_t(t) * kv_floats;
                qa.k_cache                   = k;
                qa.v_cache                   = v;
                qa.sequence                  = 0;
                qa.head_stride               = head_dim;
                qa.slots                     = static_cast<const std::int32_t*>(d_row_slots.p);
                kernels::qkv_post(qa, stream);
                sealed_piece(p, pc, qa.q_out, k, v, d_pos + pc.row, branches, shared,
                             attends ? gated + std::int64_t(pc.row) * q_floats : nullptr);
                continue;
            }
            kernels::RingCopyArgs keep;
            keep.kv_heads = kv_heads;
            keep.head_dim = head_dim;
            if (!p.full) {
                keep.src_k           = static_cast<const __half*>(p.k.p) + seq_offset;
                keep.src_v           = static_cast<const __half*>(p.v.p) + seq_offset;
                keep.dst_k           = static_cast<__half*>(staging_k.p);
                keep.dst_v           = static_cast<__half*>(staging_v.p);
                keep.src_head_stride = p.head_stride;
                keep.dst_head_stride = stage_stride;
                keep.src_ring        = p.ring;
                keep.dst_ring        = prefill_ring;
                keep.begin           = std::max(0, first - window);
                keep.end             = first;
                kernels::ring_copy(keep, stream);
                qa.k_cache     = static_cast<__half*>(staging_k.p);
                qa.v_cache     = static_cast<__half*>(staging_v.p);
                qa.sequence    = 0;
                qa.head_stride = stage_stride;
                qa.ring        = prefill_ring;
            } else {
                // full_k and full_v start at the sequence's rows (or the staging's), so the
                // kernel adds no sequence offset.
                qa.k_cache     = const_cast<__half*>(full_k);
                qa.v_cache     = const_cast<__half*>(full_v);
                qa.sequence    = 0;
                qa.seq_stride  = 0;
                qa.head_stride = p.head_stride;
            }
            if (!runs_attend) { kernels::qkv_post(qa, stream); }
            if (quantized) {
                // The piece's rows into the planes (slot = position, a branch pass's too), then
                // every row up to the piece's end back into the staging as the planes hold them.
                store_rows(p, full_k, full_v, p.head_stride, first, pc.t, first,
                           int(pc.sequence), nullptr, nullptr);
                for (const auto& [plane, dst] :
                     {std::pair{p.k_plane, full_k}, std::pair{p.v_plane, full_v}}) {
                    if (!attends) { break; }
                    kernels::KvLoadArgs load;
                    load.src             = plane;
                    load.sequence        = int(pc.sequence);
                    load.begin           = 0;
                    load.end             = first + pc.t;
                    load.heads           = kv_heads;
                    load.dst             = const_cast<__half*>(dst);
                    load.dst_head_stride = p.head_stride;
                    kernels::kv_load(load, stream);
                }
            }
            if (!attends) { continue; }
            float* piece_q = q + std::int64_t(pc.row) * q_floats;
            if (quantized && p.k_plane.rotated) {
                ops::kv128::rotate_queries(piece_q, std::int64_t(pc.t) * query_heads, stream);
            }
            gguf::FlashAttentionArgs fa;
            fa.head_dim       = head_dim;
            fa.query_heads    = query_heads;
            fa.kv_heads       = kv_heads;
            fa.tokens         = pc.t;
            fa.q              = piece_q;
            fa.q_token_stride = q_floats;
            fa.k = p.full ? full_k : static_cast<const __half*>(staging_k.p);
            fa.v = p.full ? full_v : static_cast<const __half*>(staging_v.p);
            fa.row_bytes  = std::int64_t(head_dim) * 2;
            fa.head_bytes = (p.full ? p.head_stride : stage_stride) * 2;
            fa.slots      = p.full ? pc.full_slots : prefill_ring;
            fa.mask       = p.full ? mask_full + pc.mask_at
                                   : mask_ring + std::size_t(pc.row) * prefill_ring;
            fa.first_position = first;
            fa.window         = p.full ? 0 : window;
            fa.mask_row_halves = fa.slots;
            fa.windows = (p.full ? windows.full : windows.ring) + 2 * std::size_t(pc.row);
            fa.out     = attn + std::int64_t(pc.row) * q_floats;
            fa.scale   = 1.0f / std::sqrt(float(head_dim));
            if (runs_attend) {
                const int tile = gguf::flash_attention_tile_rows(head_dim);
                auto scope     = workspace->scope();
                auto int8      = qkvg_matrix();
                auto output    = int8_matrix(p.output);
                for (std::size_t i = 0; i < piped.runs.size(); ++i) {
                    const auto [row, rows] = piped.runs[i];
                    project_run(i, int8);
                    auto run_qa      = qa;
                    run_qa.qkvg      = qa.qkvg + std::int64_t(row) * qkvg_rows;
                    run_qa.q_out     = qa.q_out + std::int64_t(row) * q_floats;
                    run_qa.positions = qa.positions + row;
                    run_qa.tokens    = rows;
                    kernels::qkv_post(run_qa, stream);
                    auto run_fa           = fa;
                    run_fa.q              = fa.q + std::int64_t(row) * q_floats;
                    run_fa.out            = fa.out + std::int64_t(row) * q_floats;
                    run_fa.mask           = static_cast<const __half*>(fa.mask) +
                                            std::int64_t(row) * fa.mask_row_halves;
                    run_fa.windows        = fa.windows + 2 * std::int64_t(row / tile);
                    run_fa.first_position = first + row;
                    run_fa.tokens         = rows;
                    gguf::flash_attention(run_fa, fa_space, fa_bytes, stream);
                    gate_rows(row, rows);
                    cross_attention(p, gated, i, output);
                }
                piped.block = -1;
            } else {
                gguf::flash_attention(fa, fa_space, fa_bytes, stream);
            }
            // The window that ends the sequence's rows of the piece goes back: all of them, or a
            // branch pass's shared rows (the branches' rows lie past them, later in the ring).
            const int kept = first + (branching ? int(shared) : pc.t);
            if (!p.full && kept > first) {
                kernels::RingCopyArgs back = keep;
                std::swap(back.src_head_stride, back.dst_head_stride);
                std::swap(back.src_ring, back.dst_ring);
                back.src_k = static_cast<const __half*>(staging_k.p);
                back.src_v = static_cast<const __half*>(staging_v.p);
                back.dst_k = static_cast<__half*>(p.k.p) + seq_offset;
                back.dst_v = static_cast<__half*>(p.v.p) + seq_offset;
                back.begin = std::max(0, kept - window);
                back.end   = kept;
                kernels::ring_copy(back, stream);
            }
        }
        if (!attends) { return false; }
        if (!runs_attend) { gate_rows(0, t); }
        if (span_gated != nullptr) { return true; }
        const int tap = spine ? spine_tap_after[li] : -1;
        if (piped.runs.empty()) {
            block_rest(li, h, gated, t, x, mlp_x, final_f32);
        } else {
            if (!runs_attend) {
                auto scope  = workspace->scope();
                auto output = int8_matrix(p.output);
                for (std::size_t i = 0; i < piped.runs.size(); ++i) {
                    cross_attention(p, gated, i, output);
                }
            }
            piped_rest(li, mlp_x);
            // The drafter reads the residual after this block, whole.
            if (tap >= 0 && tap_rows > 0) { settle(); }
        }
        store_tap(tap, h, tap_first, tap_rows);
        return true;
    }

    // A prompt pass over the rows of `pieces` (one sequence each, consecutive rows in `tokens`):
    // the products, norms and MLPs run over all its rows at once, the keys, values and attention
    // of each piece over its own sequence. Branches come with one piece.
    void pass(std::vector<PassPiece>& pieces, std::span<const std::int32_t> tokens,
              std::span<const std::uint32_t> branches, std::uint32_t shared,
              const ScoreRows* score = nullptr) {
        const int t = int(tokens.size());
        const PromptRoutes routes(*this, t);
        // No logits: a full last block only writes its keys and values (Executor::forward),
        // unless the drafter reads its output.
        const bool kv_only =
            score == nullptr && std::all_of(pieces.begin(), pieces.end(),
                                            [](const PassPiece& pc) { return pc.logit_rows == 0; });
        const bool branching = !branches.empty();
        const bool several   = pieces.size() > 1;
        for (const PassPiece& pc : pieces) {
            if (pc.first + std::uint32_t(pc.t) > options.max_context) {
                throw std::invalid_argument("muse_glimmer forward: context capacity exceeded");
            }
        }
        for (const PassPiece& pc : pieces) { back(pc.sequence, pc.first + std::uint32_t(pc.t)); }
        if (t < stream_rows) { ensure_idle_matrices(); }
        else { idle_dirty = !idle_matrices.empty(); }
        std::vector<std::int32_t> pos(t);
        for (const PassPiece& pc : pieces) {
            for (int i = 0; i < pc.t; ++i) { pos[pc.row + i] = std::int32_t(pc.first) + i; }
        }
        // A branch pass: each branch row rotates at its branch's position, and takes the cache
        // slot of its place in the chunk (`slots`, the positions a plain chunk has); `starts` its
        // branch's first row, for the masks. The shared rows keep their own positions.
        std::vector<std::int32_t> slots, starts;
        if (branching) {
            const std::uint32_t first = pieces.front().first;
            slots                     = pos;
            starts.resize(t);
            for (std::size_t b = 0, row = shared; b < branches.size(); row += branches[b++]) {
                for (std::uint32_t j = 0; j < branches[b]; ++j) {
                    pos[row + j]    = std::int32_t(first + shared + j);
                    starts[row + j] = std::int32_t(row);
                }
            }
        }
        std::vector<std::int32_t> row_sequences;
        if (options.lora) {
            row_sequences.resize(t);
            for (const PassPiece& pc : pieces) {
                std::fill_n(row_sequences.begin() + pc.row, pc.t, std::int32_t(pc.sequence));
            }
        }
        stage(tokens, pos, row_sequences, slots, starts);
        const auto* d_branch_starts =
            branching ? static_cast<const std::int32_t*>(d_starts.p) : nullptr;
        const auto* d_pos = static_cast<const std::int32_t*>(d_positions.p);
        workspace->reset();
        auto scope = workspace->scope();
        auto* h    = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
        embed(t, h);
        if (receives_media) {
            // Branch rows continue the sequence with proposed tokens: only a chunk's shared rows
            // can be a prompt's media.
            for (const PassPiece& pc : pieces) {
                const int rows = branching ? int(shared) : pc.t;
                if (rows > 0) {
                    inject(pc.sequence, pc.first, rows, h + std::size_t(pc.row) * hidden);
                }
            }
        }
        // Masks: each piece's sliding ring (its rows of mask_ring) and full-attention prefix (its
        // rows of mask_full, one after another).
        auto* mask_ring = static_cast<__half*>(
            workspace->alloc_bytes(std::size_t(t) * prefill_ring * 2).data);
        auto* mask_full     = static_cast<__half*>(this->mask_full.p);
        std::size_t mask_at = 0;
        int widest          = 0;
        for (PassPiece& pc : pieces) {
            pc.full_slots = int(round_up(pc.first + std::uint32_t(pc.t), 256));
            pc.mask_at    = mask_at;
            mask_at += std::size_t(pc.t) * std::size_t(pc.full_slots);
            widest = std::max(widest, pc.t);
            kernels::build_mask(mask_ring + std::size_t(pc.row) * prefill_ring, pc.t, prefill_ring,
                                int(pc.first), prefill_ring, window, stream, d_branch_starts,
                                int(shared));
            if (mask_full == nullptr) { continue; }
            kernels::build_mask(mask_full + pc.mask_at, pc.t, pc.full_slots, int(pc.first), 0, 0,
                                stream, d_branch_starts, int(shared));
        }
        const Windows windows = attention_windows(pieces, t, mask_ring, mask_full);
        // Each block's normalized input rows; after the last block, the final-normed rows.
        auto* x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(t) * hidden * 2).data);
        auto* mlp_x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(t) * hidden * 2).data);
        kernels::rms_norm(h, layers.front().input_norm, hidden, t, eps, x, nullptr, stream);
        // The drafter's taps of the rows each piece keeps (a branch pass's shared rows), those
        // within its window before `state_at` (or the end of the kept rows): earlier positions
        // leave the ring before any checkpoint or draft reads them. The pass stores one run of
        // rows, from the first piece's first tap on, and commits each piece's part to its lane.
        const auto kept_of = [&](const PassPiece& pc) { return branching ? int(shared) : pc.t; };
        const auto tap_from = [&](const PassPiece& pc) {
            const int kept = kept_of(pc);
            if (!options.dflash2) { return kept; }
            const std::int64_t end = pc.state_at == 0 ? std::int64_t(pc.first) + kept
                                                      : std::int64_t(pc.state_at);
            return int(std::clamp<std::int64_t>(
                end - tap_window - std::int64_t(pc.first), 0, kept));
        };
        const int kept_rows = branching ? int(shared) : t;
        const int tap_first =
            options.dflash2 ? pieces.front().row + tap_from(pieces.front()) : kept_rows;
        const int tap_rows  = kept_rows - tap_first;
        const bool last_tap = options.dflash2 && tap_rows > 0 && final_tap;
        float* final_f32    = last_tap && spine
                                  ? static_cast<float*>(
                                     workspace->alloc_bytes(std::size_t(t) * hidden * 4).data)
                                  : nullptr;
        piped = {};
        if (const int rows = run_rows(t); team != nullptr && rows < t) {
            piped.y = static_cast<float*>(
                workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
            piped.h         = h;
            piped.x         = x;
            piped.final_f32 = final_f32;
            for (int row = 0; row < t; row += rows) {
                piped.runs.push_back({row, std::min(rows, t - row)});
            }
        }
        bool finished = true;
        {
            // AW1 M2, one rule for every placement: a pass of stream_rows rows or more streams its
            // host matrices and multiplies every matrix on the device's matrix kernels, the bits
            // of an all-device pass; a narrower one gives every matrix the vector kernels' bits of
            // a one-column call (GgufColumnsAlone), which the CPU's rows reproduce column for
            // column. So no pass mixes the two orders, and the placement changes no value.
            if (kv.quantized()) { prepare_full_stage_kv(); }
            const StreamPass streamed(*this, t);
            const ops::detail::GgufColumnsAlone alone(
                !placement_routes.empty() && !streaming && t <= gguf::kWideVectorColumns &&
                std::getenv("NINFER_NO_ALONE") == nullptr && !m1_prompt_order);
            for (std::size_t li = 0; li < layers.size(); ++li) {
                const bool ran = run_block(li, pieces, t, h, x, mlp_x, final_f32, mask_ring,
                                           mask_full, windows, widest, d_pos, kv_only, last_tap,
                                           branches, shared, tap_first, tap_rows);
                if (!ran) {
                    finished = false;
                    break;
                }
            }
            streamed.finish();
        }
        settle();
        piped = {};
        if (finished && last_tap) { store_tap(spine_final_tap, final_f32, tap_first, tap_rows); }
        if (spine && tap_rows > 0) {
            for (const PassPiece& pc : pieces) {
                const int from = tap_from(pc);
                spine->commit(spine->lane(pc.sequence), pc.first + std::uint32_t(from),
                              std::uint32_t(pc.row + from - tap_first),
                              std::uint32_t(kept_of(pc) - from), stream);
            }
        }
        if (branching) {
            // Each branch's last row to the front, in branch order; a branch's last row lies at or
            // past its index, so no copy overwrites a later one's source. The sequence ends after
            // its shared rows, its window there.
            const PassPiece& pc = pieces.front();
            std::size_t row     = shared;
            for (std::size_t b = 0; b < branches.size() && head_rows > 0; ++b) {
                row += branches[b];
                if (row - 1 == b) { continue; }
                CUDA_CHECK(cudaMemcpyAsync(x + std::int64_t(b) * hidden,
                                           x + std::int64_t(row - 1) * hidden,
                                           std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice,
                                           stream));
            }
            head_logits(x, pc.logit_rows, 0);
            positions[pc.sequence]  = pc.first + shared;
            ring_floor[pc.sequence] = pc.first + shared;
            return;
        }
        if (score != nullptr) {
            // The head's rows, a logits buffer at a time.
            for (int at = 0; at < t; at += int(kMaxLogitRows)) {
                const int rows = std::min(int(kMaxLogitRows), t - at);
                if (!score->before(std::size_t(at) + rows)) { continue; }
                head_logits(x + std::int64_t(at) * hidden, rows, 0);
                score->hand(std::size_t(at), row_logits(std::size_t(rows)));
            }
        } else if (!kv_only && !several) {
            const PassPiece& pc = pieces.front();
            head_logits(x + std::int64_t(t - pc.logit_rows) * hidden, pc.logit_rows, 0);
        } else if (!kv_only) {
            // Each logit piece's last row to the front, in piece order; a piece's last row lies at
            // or past its index, so no copy overwrites a later one's source.
            int column = 0;
            for (const PassPiece& pc : pieces) {
                if (pc.logit_rows == 0) { continue; }
                const int row = pc.row + pc.t - 1;
                if (row != column && head_rows > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(x + std::int64_t(column) * hidden,
                                               x + std::int64_t(row) * hidden,
                                               std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice,
                                               stream));
                }
                ++column;
            }
            head_logits(x, column, 0);
        }
        for (const PassPiece& pc : pieces) {
            positions[pc.sequence]  = pc.first + std::uint32_t(pc.t);
            ring_floor[pc.sequence] = pc.first + std::uint32_t(pc.t);
        }
    }

    // ---- Decode -----------------------------------------------------------------------------------

    // A decode call's gated attention over the F16 caches or the quantized planes.
    void decode_planes(const LayerPlan& p, const float* q, const float* qkvg, int b,
                       __nv_bfloat16* out, bool pair_rows, bool tree) {
        auto scope       = workspace->scope();
        const int splits = p.full ? decode_splits_full : decode_splits_sliding;
        kernels::DecodeAttentionArgs da;
        da.q           = q;
        da.k_cache     = static_cast<const __half*>(p.k.p);
        da.v_cache     = static_cast<const __half*>(p.v.p);
        da.k_plane     = p.k_plane;
        da.v_plane     = p.v_plane;
        da.seq_stride  = p.seq_stride;
        da.head_stride = p.head_stride;
        da.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
        da.positions   = static_cast<const std::int32_t*>(d_positions.p);
        da.batch       = b;
        da.query_heads = query_heads;
        da.kv_heads    = kv_heads;
        da.ring        = p.ring;
        da.window      = window;
        da.splits      = splits;
        da.paths       = tree ? static_cast<const std::int32_t*>(d_starts.p) : nullptr;
        da.pair_rows   = p.full && pair_rows;
        da.scale       = 1.0f / std::sqrt(float(head_dim));
        da.gate        = qkvg + (query_heads + 2 * kv_heads) * head_dim;
        da.gate_stride = qkvg_rows;
        da.partial     = static_cast<float*>(
            workspace
                ->alloc_bytes(kernels::decode_attention_workspace_floats(b, query_heads, splits) *
                              4)
                .data);
        da.out = out;
        kernels::decode_attention(da, stream);
    }

    // One token per row; tokens, positions and sequences already staged on the device. With
    // `keep` (a decode step) each row's drafter taps go into its sequence's lane; a verification
    // keeps them for commit(). With `one` the rows are one sequence's consecutive positions,
    // which a sealed block reads in one call over its pages.
    void decode_body(int b, bool keep, bool one = false, bool pair_rows = false, bool tree = false) {
        if (compact_gates) { host_rows->begin_pass(); }
        const bool gemv_order = !keep && options.draft_gemv_order;
        // AW1: every column of a decode or verification call takes the bits of a one-column call
        // on the GGUF vector kernels' wide form (up to gguf::kWideVectorColumns), as the CPU's
        // host rows give them: drafted text is plain text at every draft width.
        const ops::detail::GgufColumnsAlone alone(gguf_text_blocks &&
                                                  std::getenv("NINFER_NO_ALONE") == nullptr);
        workspace->reset();
        auto scope = workspace->scope();
        auto* h    = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * hidden * 4).data);
        embed(b, h);
        auto* x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(b) * hidden * 2).data);
        auto* mlp_x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(b) * hidden * 2).data);
        float* final_f32 =
            spine && spine_final_tap >= 0
                ? static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * hidden * 4).data)
                : nullptr;
        kernels::rms_norm(h, layers.front().input_norm, hidden, b, eps, x, nullptr, stream);
        const int q_floats = query_heads * head_dim;
        reads_ahead        = ahead != nullptr && b <= ahead->columns();

        const struct Reset {
            bool& flag;

            ~Reset() { flag = false; }
        } reset{reads_ahead};
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const LayerPlan& p = layers[li];
            auto layer_scope   = workspace->scope();
            if (reads_ahead) { read_attention_ahead(li); }
            if (kv_heads == 0) { // a rank past the KV heads: the block's rest
                block_rest(li, h, nullptr, b, x, mlp_x, final_f32);
                continue;
            }
            auto* qkvg =
                static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * qkvg_rows * 4).data);
            project(x, p.qkvg, qkvg, b, gemv_order);
            auto* q =
                static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * q_floats * 4).data);
            kernels::QkvArgs qa;
            qa.qkvg        = qkvg;
            qa.tokens      = b;
            qa.query_heads = query_heads;
            qa.kv_heads    = kv_heads;
            qa.eps         = eps;
            qa.q_scale     = q_scale;
            qa.positions   = static_cast<const std::int32_t*>(d_positions.p);
            qa.inv_freq    = p.full ? nullptr : static_cast<const float*>(inv_freq.p);
            qa.q_out       = q;
            qa.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
            const bool quantized = p.full && kv.quantized();
            const bool seals     = p.full && kv.sealed();
            if (seals || quantized) {
                // Row r's K and V at a workspace staging: a sealed call's rows [r][KV heads][D],
                // a quantized block's [KV heads][r][D], then into the planes at its sequence and
                // position.
                auto* rows = static_cast<__half*>(
                    workspace
                        ->alloc_bytes(std::size_t(b) * 2 * kv_heads * head_dim * sizeof(__half))
                        .data);
                qa.k_cache     = rows;
                qa.v_cache     = rows + std::int64_t(b) * kv_heads * head_dim;
                qa.sequences   = nullptr;
                qa.sequence    = 0;
                qa.seq_stride  = 0;
                qa.head_stride = seals ? head_dim : std::int64_t(b) * head_dim;
                qa.ring        = 0;
                qa.slots       = static_cast<const std::int32_t*>(seals ? d_row_slots.p
                                                                         : d_identity.p);
            } else {
                qa.k_cache     = static_cast<__half*>(p.k.p);
                qa.v_cache     = static_cast<__half*>(p.v.p);
                qa.seq_stride  = p.seq_stride;
                qa.head_stride = p.head_stride;
                qa.ring        = p.ring;
                qa.slots       = tree ? static_cast<const std::int32_t*>(d_slots.p) : nullptr;
            }
            kernels::qkv_post(qa, stream);
            if (quantized) {
                store_rows(p, qa.k_cache, qa.v_cache, qa.head_stride, 0, b, 0, 0,
                           static_cast<const std::int32_t*>(tree ? d_slots.p : d_positions.p),
                           static_cast<const std::int32_t*>(d_sequences.p));
                if (p.k_plane.rotated) {
                    ops::kv128::rotate_queries(q, std::int64_t(b) * query_heads, stream);
                }
            }
            auto* gated = static_cast<__nv_bfloat16*>(
                workspace->alloc_bytes(std::size_t(b) * q_floats * 2).data);
            if (seals) {
                auto call      = sealed_call(q, qa.k_cache, qa.v_cache, one ? b : 1, one ? 1 : b);
                call.positions = static_cast<const std::int32_t*>(d_positions.p);
                call.sequences = static_cast<const std::int32_t*>(d_sequences.p);
                call.out       = gated;
                sealed.attend(sealed_layer(p), call, *workspace, stream);
                kernels::GateArgs g;
                g.attn_bf16   = gated;
                g.qkvg        = qkvg;
                g.qkvg_stride = qkvg_rows;
                g.gate        = (query_heads + 2 * kv_heads) * head_dim;
                g.width       = q_floats;
                g.tokens      = b;
                g.out         = gated;
                kernels::gate(g, stream);
            } else {
                decode_planes(p, q, qkvg, b, gated, pair_rows, tree);
            }
            block_rest(li, h, gated, b, x, mlp_x, final_f32, gemv_order);
            store_tap(spine ? spine_tap_after[li] : -1, h, 0, b);
        }
        if (final_f32 != nullptr) { store_tap(spine_final_tap, final_f32, 0, b); }
        head_logits(x, b, 0, gemv_order);
        if (reads_ahead) { ahead->join(stream); }
        if (spine && keep) {
            // At most commit_rows rows a call.
            const int step = int(std::min(options.sequences, kSpineRows));
            for (int at = 0; at < b; at += step) {
                const int n = std::min(step, b - at);
                spine->commit_rows(
                    Tensor(static_cast<std::int32_t*>(d_sequences.p) + at, DType::I32, {n}),
                    Tensor(static_cast<std::int32_t*>(d_positions.p) + at, DType::I32, {n}),
                    std::uint32_t(at), stream);
            }
        }
    }

    // Runs `body` from the graph of `key`: eagerly the first time, so every kernel is loaded
    // before the capture, then captured and replayed.
    template <typename Body>
    void run_graph(std::uint32_t key, Body&& body) {
        if (!options.cuda_graphs) {
            body();
            return;
        }
        GraphEntry& entry = graphs[key];
        if (!entry.warmed) {
            body();
            entry.warmed = true;
            return;
        }
        if (team != nullptr) {
            run_team_graph(entry, body);
            return;
        }
        if (!entry.executable.ready()) {
            // Its kernels release their dependents early (pdl::arch_enter_glue), so the captured
            // launches become programmatic dependents on an sm_90+ device.
            entry.definition.capture(stream, [&] {
                const pdl::ArchScope dependents;
                body();
            });
            entry.executable.instantiate(entry.definition);
        }
        entry.executable.launch(stream);
    }

    // A team's graph: one over every rank's stream, which rank 0 captures, instantiates and
    // launches. Each rank's work joins rank 0's capture through an event (fork) and leaves it
    // through another (join). A launch follows every rank's earlier work, and each rank's later
    // work follows the launch.
    template <typename Body>
    void run_team_graph(GraphEntry& entry, Body&& body) {
        if (!entry.captured) {
            const auto ranked = [&] {
                // Its kernels release their dependents early (pdl::arch_enter_glue), so the
                // captured launches become programmatic dependents on an sm_90+ device.
                const pdl::ArchScope dependents;
                team->record(rank, [&] {
                    team->fork(rank);
                    body();
                    team->join(rank);
                });
            };
            if (root()) {
                entry.definition.capture(stream, ranked);
                entry.executable.instantiate(entry.definition);
            } else {
                ranked();
            }
            // Other streams remain in capture until rank 0 ends it. Keep the replay's
            // join events outside the graph.
            team->meet(rank);
            entry.captured = true;
        }
        team->join(rank);
        if (root()) { entry.executable.launch(stream); }
        team->fork(rank);
    }

    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens) {
        const int b = int(sequences.size());
        if (b <= 0 || std::uint32_t(b) > options.sequences || tokens.size() != sequences.size() ||
            b > ops::kMaximumDecodeRows) {
            throw std::invalid_argument("muse_glimmer decode: invalid batch");
        }
        std::vector<std::int32_t> pos(b), seq(b);
        for (int i = 0; i < b; ++i) {
            if (sequences[i] >= options.sequences) {
                throw std::invalid_argument("muse_glimmer decode: invalid sequence");
            }
            if (positions[sequences[i]] + 1 > options.max_context) {
                throw std::invalid_argument("muse_glimmer decode: context capacity exceeded");
            }
            pos[i] = std::int32_t(positions[sequences[i]]);
            seq[i] = std::int32_t(sequences[i]);
        }
        for (int i = 0; i < b; ++i) { back(sequences[i], positions[sequences[i]] + 1); }
        ensure_idle_matrices();
        stage(tokens, pos, seq);
        run_graph(std::uint32_t(b), [&] { decode_body(b, true); });
        for (int i = 0; i < b; ++i) {
            const std::uint32_t at = positions[sequences[i]]++;
            seal_rows(sequences[i], at, at + 1);
        }
    }

    // ---- Speculative rounds -----------------------------------------------------------------------

    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {}, const dspine::ProposalTree* tree = nullptr) {
        const int n = int(sequences.size());
        if (tree && (!options.draft_tree || n != 1 || sequences.front() != 0 ||
                     options.sequences != 1 || tokens.size() > 32 ||
                     kv.sealed() || model.ranks() != 1)) {
            throw std::invalid_argument("invalid Muse tree verification");
        }
        if (verify_drafts == 0 || n <= 0 ||
            (widths.empty() && tokens.size() % sequences.size() != 0) ||
            (!widths.empty() && widths.size() != sequences.size())) {
            throw std::invalid_argument("muse_glimmer verify: invalid call");
        }
        std::vector<std::uint32_t> row_widths(widths.begin(), widths.end());
        if (row_widths.empty()) { row_widths.assign(n, std::uint32_t(tokens.size()) / n); }
        int rows = 0;
        for (const std::uint32_t w : row_widths) {
            if (w < 1 || w > verify_drafts + 1) {
                throw std::invalid_argument("muse_glimmer verify: invalid width");
            }
            rows += int(w);
        }
        if (std::size_t(rows) != tokens.size() || rows > decode_rows()) {
            throw std::invalid_argument("muse_glimmer verify: invalid width");
        }
        std::vector<std::int32_t> pos(rows), seq(rows);
        for (int j = 0, at = 0; j < n; ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + j, s) != 0) {
                throw std::invalid_argument("muse_glimmer verify: invalid sequence");
            }
            if (positions[s] + row_widths[j] > options.max_context) {
                throw std::invalid_argument("muse_glimmer verify: context capacity exceeded");
            }
            for (std::uint32_t i = 0; i < row_widths[j]; ++i, ++at) {
                pos[at] = std::int32_t(positions[s] + i);
                seq[at] = std::int32_t(s);
            }
        }
        for (int j = 0; j < n; ++j) { back(sequences[j], positions[sequences[j]] + row_widths[j]); }
        ensure_idle_matrices();
        if (tree) {
            std::array<std::int32_t, 32> logical{};
            for (int i = 0; i < rows; ++i) { logical[i] = pos.front() + tree->depth[i]; }
            stage(tokens, {logical.data(), tokens.size()}, seq, pos, {tree->mask.data(), tokens.size()});
            run_graph(kTreeVerifyKey + std::uint32_t(rows), [&] { decode_body(rows, false, true, false, true); });
            verify_widths = std::move(row_widths);
            return;
        }
        stage(tokens, pos, seq);
        const bool one = n == 1;
        const bool pair =
            one && (rows == 8 || rows == 16) && paired_rows[rows / 16] && pos[0] >= 16384;
        const auto key = pair ? kPairVerifyKey : (!one && kv.sealed() ? kSealedVerifyKey : kVerifyKey);
        run_graph(key + std::uint32_t(rows), [&] { decode_body(rows, false, one, pair); });
        verify_widths = std::move(row_widths);
    }

    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept) {
        if (kept.size() != sequences.size() || verify_widths.size() != sequences.size()) {
            throw std::invalid_argument("muse_glimmer commit: invalid call");
        }
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences || kept[j] < 1 || kept[j] > verify_widths[j]) {
                throw std::invalid_argument("muse_glimmer commit: invalid row");
            }
        }
        // The verification left each sequence's taps at its rows' columns, in call order.
        if (spine) {
            std::vector<dspine::Runtime::Kept> rows;
            for (std::size_t j = 0, column = 0; j < sequences.size();
                 column += verify_widths[j++]) {
                rows.push_back({spine->lane(sequences[j]), positions[sequences[j]],
                                std::uint32_t(column), kept[j]});
            }
            spine->commit_round(rows, stream);
        }
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            seal_rows(s, positions[s], positions[s] + kept[j]);
            positions[s] += kept[j];
        }
        verify_widths.clear();
    }

    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> samplers = {}, dspine::ProposalTree* tree = nullptr) {
        if (!spine) { throw std::logic_error("muse_glimmer: an executor without a drafter"); }
        std::vector<std::uint32_t> lanes, at;
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + std::ptrdiff_t(j), s) != 0) {
                throw std::invalid_argument("muse_glimmer draft: invalid sequence");
            }
            lanes.push_back(spine->lane(s));
            at.push_back(positions[s]);
        }
        spine->draft(lanes, anchors, at, k, drafts, confidence, stream, samplers, tree);
    }

    // ---- The shared KV page pool -----------------------------------------------------------------

    // Before a call that writes or reads `sequence`'s positions below `end`, outside capture: its
    // full blocks' rows are mapped through the 256-slot tile that holds `end`. A single
    // sequence can lend even positions reserved for future output until it reaches them.
    void back(std::uint32_t sequence, std::uint32_t end) {
        if (!pages) { return; }
        if (pages->reserve(sequence, end, stream)) {
            if (!loan && loan_limit && options.sequences == 1) { plan_loan(); }
            return;
        }
        // The loan holds granules the pool now needs: it goes back first, then the KV takes them.
        release_loan();
        if (!pages->reserve(sequence, end, stream)) {
            throw InsufficientMemory("Muse Glimmer: the KV page pool has no pages left for " +
                                     std::to_string(end) + " positions of sequence " +
                                     std::to_string(sequence) + "; raise --kv-page-budget");
        }
    }

    // The pages of `sequence` past `positions` (never past its own position) go back to the pool
    // once the stream has finished with them.
    void trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
        if (!pages) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        pages->trim(sequence, std::max(tokens, positions.at(sequence)));
        // A shorter context can lend the granules it just returned. This is outside capture, and
        // plan_loan() takes the same worker lock and stream drain as the initial loan.
        plan_loan();
    }

    // A few rows of a matrix whose prompt passes go through cuBLAS, in each form that some pass
    // takes (nvfp4_cublas_exact, the int8 one): the library sets up the products of a data type at
    // the first one, for about 0.1 s.
    void warm_cublas() {
        constexpr std::int32_t t = ops::detail::kNvfp4CublasFloorTokens + 1;
        const auto widest        = std::int32_t(options.prefill_chunk);
        const auto whole         = [](const JointProjection& w) {
            return w.parts.size() == 1 ? &w.parts.front() : nullptr;
        };
        bool exact = false, int8 = false;
        for (const LayerPlan& p : layers) {
            // The smallest first: an int8 form is the whole matrix.
            for (const ops::SingleProjectionWeight* w :
                 {&p.output, whole(p.qkvg), &p.down, whole(p.gate_up)}) {
                if (w == nullptr) { continue; }
                const bool in_bf16 = !exact && exact_rows(*w, t, widest);
                const bool in_int8 = !int8 && takes_int8(*w, t, widest);
                if (!in_bf16 && !in_int8) { continue; }
                auto scope       = workspace->scope();
                const auto k     = w->weight.k;
                const auto bytes = std::size_t(k) * t * sizeof(__nv_bfloat16);
                const Tensor x(workspace->alloc_bytes(bytes).data, DType::BF16, {k, t});
                CUDA_CHECK(cudaMemsetAsync(x.data, 0, bytes, stream));
                if (in_bf16) {
                    auto product = workspace->scope();
                    void* rows   = workspace->alloc_bytes(std::size_t(128) * t * 4).data;
                    ops::detail::nvfp4_cublas_exact(x, w->weight, 0, 128, rows, DType::FP32, 128,
                                                    *workspace, stream);
                    exact = true;
                }
                if (in_int8) {
                    auto form = ops::detail::nvfp4_cublas_matrix(w->weight, *workspace);
                    auto* out = static_cast<float*>(
                        workspace->alloc_bytes(std::size_t(w->weight.n) * t * 4).data);
                    ops::detail::nvfp4_cublas_write(form, x, stream);
                    ops::detail::nvfp4_cublas_multiply(form, x, out, *workspace, stream);
                    int8 = true;
                }
            }
        }
    }

    void warm_up() {
        // The prompt route once (kernels load at first launch) with a product of each cuBLAS form
        // that wide passes take, then each decode batch's graph and each verification width's.
        // The drafter drafts at every width once. With the KV page pool only the batches whose
        // sequences it holds at once; the others capture while serving.
        if (spine) { spine->prepare(stream); }
        const std::vector<std::int32_t> prompt(std::min<std::uint32_t>(options.prefill_chunk, 16),
                                               2);
        forward(0, prompt, 1);
        warm_cublas();
        if (options.fast_prefill_int8_cores) { // and a pass wide enough for its route
            positions[0] = 0;
            const std::vector<std::int32_t> wide(
                std::min<std::uint32_t>(options.prefill_chunk, kNarrowPassRows + 1), 2);
            forward(0, wide, 1);
        }
        if (spine) {
            const std::uint32_t s      = 0;
            const std::int32_t anchor = 2;
            for (std::uint32_t k = 1; k <= options.draft_tokens; ++k) {
                std::vector<std::int32_t> drafts(k);
                std::vector<float> confidence(k);
                draft({&s, 1}, {&anchor, 1}, k, drafts, confidence);
            }
        }
        positions[0] = 0;
        std::vector<std::uint32_t> sequences;
        std::vector<std::int32_t> tokens;
        for (std::uint32_t b = 1; b <= std::min<std::uint32_t>(options.sequences, 8); ++b) {
            const bool held = pages == nullptr || pages->reserve(b - 1, 1, stream) ||
                              (release_loan(), pages->reserve(b - 1, 1, stream));
            if (!(team != nullptr ? team->all(rank, held) : held)) { break; }
            sequences.push_back(b - 1);
            tokens.push_back(2);
            for (int pass = 0; pass < 2; ++pass) { // eagerly, then captured
                decode(sequences, tokens);
                for (const std::uint32_t s : sequences) { positions[s] = 0; }
            }
        }
        // The drafter's full round, and a table's rows, which may take more.
        for (const std::uint32_t k : {options.draft_tokens, verify_drafts}) {
            if (k == 0) { continue; }
            const std::uint32_t s = 0;
            std::vector<std::int32_t> row(k + 1, 2);
            for (int pass = 0; pass < 2; ++pass) {
                verify({&s, 1}, row);
                const std::uint32_t one = 1;
                commit({&s, 1}, {&one, 1});
                positions[0] = 0;
            }
            if (k == verify_drafts) { break; }
        }
        time_tree_rounds();
        time_shared_rounds();
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        if (pages) {
            for (std::uint32_t s = 0; s < options.sequences; ++s) { pages->trim(s, 0); }
        }
    }

    // Qwen4's plan_batch_widths (03a54e6a) and Glimmer's time_shared_rounds
    // (6af70cd5), here for the fast host tiles. One DFlash2 pass supplies all
    // tree widths. Time the graph replay, including the CPU's work, with the
    // same full proposal depth independent of the number of verified nodes.
    void time_tree_rounds() {
        if (!options.draft_tree_auto || !host_rows || !spine || options.sequences != 1) { return; }
        const std::uint32_t s = 0, one = 1;
        const std::int32_t anchor = 2;
        const auto k = options.draft_tokens;
        tree_round_seconds.clear();
        for (const std::uint32_t rows : {2U, 4U, 6U, 8U, 10U, 12U, 16U}) {
            if (rows > std::min(k, options.draft_tree) + 1 || rows > options.max_context) { break; }
            double seconds = 0;
            for (int pass = 0; pass < 3; ++pass) {
                dspine::ProposalTree tree;
                tree.budget = int(rows - 1);
                CUDA_CHECK(ninfer::wait_for_stream(stream));
                const auto start = std::chrono::steady_clock::now();
                draft({&s, 1}, {&anchor, 1}, k, {}, {}, {}, &tree);
                if (tree.count + 1 != int(rows)) { break; }
                verify({&s, 1}, {tree.token.data(), rows}, {}, &tree);
                commit({&s, 1}, {&one, 1});
                CUDA_CHECK(ninfer::wait_for_stream(stream));
                positions[0] = 0;
                seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            }
            if (seconds > 0) {
                tree_round_seconds.emplace_back(rows, seconds);
                std::fprintf(stderr, "muse tree: %u columns, %.2f ms per round at startup\n",
                             rows, 1000.0 * seconds);
            }
        }
    }

    // The rounds several requests share, one of each total that the plan's first rounds choose from
    // (runtime::kSharedRoundTotals): captured, then timed by a replay, whose time the plan starts
    // from. A wider round is captured while serving.
    void time_shared_rounds() {
        const std::uint32_t most = std::min(options.sequences, Executor::kMaxDraftedSequences);
        if (options.shared_rows == 0 || most < 2) { return; }
        const std::uint32_t widest =
            std::min(options.shared_rows,
                     std::max(16U, most * (runtime::SharedRoundPlanner::kFirstDrafts + 1)));
        for (const std::uint32_t rows : runtime::kSharedRoundTotals) {
            // As few sequences as hold the rows, two at least.
            const std::uint32_t n = std::max(2U, (rows + verify_drafts) / (verify_drafts + 1));
            if (rows > widest || n > most) { break; }
            std::vector<std::uint32_t> sequences(n), widths(n, rows / n);
            std::iota(sequences.begin(), sequences.end(), 0U);
            for (std::uint32_t s = 0; s < rows % n; ++s) { ++widths[s]; }
            bool held = true;
            for (std::uint32_t s = 0; pages && s < n; ++s) {
                held = held && pages->reserve(s, widths[s], stream);
            }
            if (!(team != nullptr ? team->all(rank, held) : held)) { break; }
            const std::vector<std::int32_t> tokens(rows, 2);
            const std::vector<std::uint32_t> kept(n, 1U);
            double seconds = 0.0;
            for (int pass = 0; pass < 3; ++pass) { // eagerly, captured, timed
                CUDA_CHECK(ninfer::wait_for_stream(stream));
                const auto start = std::chrono::steady_clock::now();
                verify(sequences, tokens, widths);
                CUDA_CHECK(ninfer::wait_for_stream(stream));
                seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                commit(sequences, kept);
                for (const std::uint32_t s : sequences) { positions[s] = 0; }
            }
            shared_round_seconds.emplace_back(rows, seconds);
        }
    }

    // ---- Checkpoints, images and rewinds ----------------------------------------------------------

    // What a block holds of one sequence beside rows by position, (start, bytes) of K and V: a
    // sliding block's rings or a sealed full block's edge store; nothing for another full block.
    std::vector<std::pair<std::uint8_t*, std::size_t>> ring_buffers(const LayerPlan& p,
                                                                    std::uint32_t sequence) const {
        if (kv_heads == 0 || (p.full && !kv.sealed())) { return {}; }
        if (p.full) {
            const std::size_t bytes = sealed.edge_bytes() / 2;
            auto* edges = static_cast<std::uint8_t*>(p.edges.p) + 2 * bytes * sequence;
            return {{edges, bytes}, {edges + bytes, bytes}};
        }
        const std::size_t bytes = std::size_t(p.seq_stride) * sizeof(__half);
        return {{static_cast<std::uint8_t*>(p.k.p) + sequence * bytes, bytes},
                {static_cast<std::uint8_t*>(p.v.p) + sequence * bytes, bytes}};
    }

    void copy_rings(std::uint32_t sequence, bool save) {
        if (!options.checkpoints) {
            throw std::logic_error("muse_glimmer: an executor without checkpoints");
        }
        if (spine) {
            const std::uint32_t live = spine->lane(sequence), kept = spine->lane(sequence, 1);
            spine->copy_lane(save ? live : kept, save ? kept : live, stream);
        }
        for (const LayerPlan& p : layers) { copy_layer_rings(p, sequence, save); }
    }

    void copy_layer_rings(const LayerPlan& p, std::uint32_t sequence, bool save) {
        const auto rings = ring_buffers(p, sequence);
        for (std::size_t i = 0; i < rings.size(); ++i) {
            auto* kept = static_cast<std::uint8_t*>(p.checkpoint[i].p) + sequence * rings[i].second;
            CUDA_CHECK(cudaMemcpyAsync(save ? kept : rings[i].first,
                                       save ? rings[i].first : kept, rings[i].second,
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }

    // The blocks an image at `position` starts with.
    [[nodiscard]] std::uint32_t image_blocks(std::uint32_t position) const noexcept {
        return options.image_blocks ? whole_image_blocks(position) : 0;
    }

    // The full-attention rows of `tokens` positions.
    [[nodiscard]] std::uint64_t full_bytes(std::uint32_t tokens) const {
        std::uint64_t bytes = 0;
        for (const LayerPlan& p : layers) {
            if (p.full) { bytes += std::uint64_t(kv_heads) * tokens * full_row_bytes(); }
        }
        return bytes;
    }

    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const {
        std::uint64_t bytes = full_bytes(position);
        for (const LayerPlan& p : layers) {
            for (const auto& rings : ring_buffers(p, 0)) { bytes += rings.second; }
        }
        return bytes + (spine ? spine->image_bytes(position) : 0);
    }

    // Copies a sequence's image between the device and the host pages from page `first_page` on:
    // its blocks, then the rings (from or to its checkpoint with `checkpoint`) and the
    // full-attention rows past them below `position`.
    void copy_image(std::uint32_t sequence, std::uint32_t position,
                    std::span<std::byte* const> pages, std::size_t page_bytes, bool save,
                    bool checkpoint, std::size_t first_page = 0) {
        if (page_bytes == 0 ||
            pages.size() < (image_bytes(position) + page_bytes - 1) / page_bytes) {
            throw std::invalid_argument("muse_glimmer image: pages do not hold the image");
        }
        std::size_t at = 0;
        for (std::uint32_t block = 0; block < image_blocks(position); ++block) {
            at = copy_image_part(sequence, position, block, pages, page_bytes, save, checkpoint,
                                 first_page, at);
        }
        (void)copy_image_part(sequence, position, std::nullopt, pages, page_bytes, save,
                              checkpoint, first_page, at);
    }

    // One part of copy_image() from byte `at` of the image on, returning the byte after it: whole
    // image block `block`'s positions of every full block, or (none) the rest. A team's image lays
    // each whole block out rank by rank, then each rank's rest (Executor::save_image).
    std::size_t copy_image_part(std::uint32_t sequence, std::uint32_t position,
                                std::optional<std::uint32_t> block,
                                std::span<std::byte* const> pages, std::size_t page_bytes,
                                bool save, bool checkpoint, std::size_t first_page,
                                std::size_t at) {
        const auto copy = [&](std::uint8_t* device_bytes, std::size_t bytes) {
            while (bytes > 0) {
                const std::size_t in_page = std::min(bytes, page_bytes - at % page_bytes);
                std::byte* host           = pages[at / page_bytes] + at % page_bytes;
                if (at / page_bytes < first_page) {
                    // held already
                } else {
                    copy_image_run(device_bytes, host, in_page, save, stream);
                }
                device_bytes += in_page;
                bytes -= in_page;
                at += in_page;
            }
        };
        // Each head's positions [begin, end) of a full-attention layer, area by area (F16 K and V,
        // the planes' codes and scales, or the sealed pages of every head).
        const auto full = [&](const LayerPlan& p, std::size_t begin, std::size_t end) {
            for (const KvArea* area : full_areas(p)) {
                auto* base = static_cast<std::uint8_t*>(area->p) +
                             std::size_t(sequence) * area->rows * area->row_bytes +
                             begin * area->position_bytes;
                for (int h = 0; h < area->rows; ++h) {
                    copy(base + h * area->row_bytes, (end - begin) * area->position_bytes);
                }
            }
        };
        if (block) {
            const std::size_t begin = std::size_t(*block) * kImageBlockTokens;
            for (const LayerPlan& p : layers) {
                if (p.full) { full(p, begin, begin + kImageBlockTokens); }
            }
            return at;
        }
        const std::size_t whole = std::size_t(image_blocks(position)) * kImageBlockTokens;
        for (const LayerPlan& p : layers) {
            if (p.full) { full(p, whole, position); }
            const auto rings = ring_buffers(p, sequence);
            for (std::size_t i = 0; i < rings.size(); ++i) {
                std::uint8_t* device_bytes =
                    checkpoint ? static_cast<std::uint8_t*>(p.checkpoint[i].p) +
                                     sequence * rings[i].second
                               : rings[i].first;
                copy(device_bytes, rings[i].second);
            }
        }
        if (spine) {
            spine->copy_image(spine->lane(sequence, checkpoint ? 1 : 0), position, copy);
        }
        return at;
    }

    SequenceImage save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes,
                             std::size_t first_page) {
        const std::uint32_t position = at != nullptr ? at->position : positions.at(sequence);
        copy_image(sequence, position, pages, page_bytes, true, at != nullptr, first_page);
        return {position, at ? at->lora : lora_keys.at(sequence)};
    }

    void load_image(std::uint32_t sequence, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes) {
        if (image.position > options.max_context) {
            throw std::invalid_argument("muse_glimmer load_image: invalid image");
        }
        back(sequence, image.position);
        copy_image(sequence, image.position, pages, page_bytes, false, false);
        positions.at(sequence) = image.position;
        lora_keys.at(sequence) = image.lora;
        image_floors.loaded(sequence);
        ring_floor.at(sequence) = image.position;
    }

    void snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
        copy_rings(sequence, true);
        out.position = positions[sequence];
        out.lora     = lora_keys[sequence];
    }

    void restore(std::uint32_t sequence, const SequenceSnapshot& from) {
        copy_rings(sequence, false);
        positions[sequence] = from.position;
        lora_keys[sequence] = from.lora;
        image_floors.lower(sequence, from.position);
        ring_floor[sequence] = from.position;
    }

    // A position's window lies in the rings while the sequence has written fewer positions past
    // it than the rings hold beyond the window and a round's drafts, and the rings held the window
    // before it when they last came whole. The full-attention rows are kept by position; a sealed
    // cache's edge store holds fewer than the rings.
    [[nodiscard]] std::int64_t rewind_slack() const {
        const std::int64_t rings = std::int64_t(ring) - window - std::int64_t(verify_drafts);
        return kv.sealed() ? std::min<std::int64_t>(
                                 rings, models::SealedSequences::rewind_reach(verify_drafts))
                           : rings;
    }

    std::uint32_t rewind_reach(std::uint32_t sequence, std::uint32_t position) const {
        if (position < ring_floor.at(sequence) || position > positions.at(sequence)) { return 0; }
        return std::uint32_t(std::max<std::int64_t>(0, rewind_slack()));
    }

    bool rewind(std::uint32_t sequence, std::uint32_t tokens) {
        const std::uint32_t at = positions.at(sequence);
        if (tokens > at || at - tokens < ring_floor[sequence] ||
            std::int64_t(tokens) > rewind_slack()) {
            return false;
        }
        positions[sequence] = at - tokens;
        image_floors.lower(sequence, at - tokens);
        return true;
    }
};

namespace {

// The widest block a divided drafter runs: an anchor and its drafts for each row of a proposal.
std::size_t drafter_columns(const ExecutorOptions& options) {
    return options.dflash2
               ? std::size_t(options.draft_tokens + 1) * std::min(options.sequences, kSpineRows)
               : 0;
}

// The most a rank brings to rank 0 at once: its capped logits of a head pass, or its candidate
// lists of a proposal.
std::size_t team_gather_bytes(const Model& model, const ExecutorOptions& options) {
    if (!model.head_divided()) { return 0; }
    std::size_t rows = 0;
    for (std::size_t r = 1; r < model.ranks(); ++r) {
        rows = std::max<std::size_t>(rows, model.share(r).head_end - model.share(r).head_begin);
    }
    return std::max(rows * kHeadRows * sizeof(__nv_bfloat16),
                    drafter_columns(options) * 16 * sizeof(std::int64_t));
}

// A team's exchange: a slot holds the widest call's FP32 partial of the hidden rows.
TensorParallelExchangeOptions team_exchange(const Model& model, const ExecutorOptions& options) {
    TensorParallelExchangeOptions exchange;
    const std::size_t rows = std::max<std::size_t>(
        std::min<std::uint32_t>(options.prefill_chunk, 4096),
        std::max<std::size_t>(
            {ops::kMaximumDecodeRows, options.lookup_tokens + 1, drafter_columns(options)}));
    exchange.slot_bytes = rows * model.config().hidden_size * sizeof(float);
    exchange.transport  = options.tensor_transport;
    exchange.rounded_partials = options.tensor_prompt_partials;
    exchange.stage_pieces     = true;
    return exchange;
}

} // namespace

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options) {
    if (model.ranks() <= 1) {
        impl_ = std::make_unique<Impl>(model, device, options);
        return;
    }
    if (model.ranks() != device.size()) {
        throw std::invalid_argument("muse_glimmer executor: the model was loaded over " +
                                    std::to_string(model.ranks()) + " devices, the context has " +
                                    std::to_string(device.size()));
    }
    team_ = std::make_unique<RankTeam>(device, team_exchange(model, options),
                                       team_gather_bytes(model, options));
    for (std::size_t r = 0; r < device.size(); ++r) {
        const RankBinding bind(device, r);
        auto impl = std::make_unique<Impl>(model, device, options, r, team_.get());
        if (r == 0) {
            impl_ = std::move(impl);
        } else {
            impl->tap_window = impl_->tap_window;
            impl->final_tap  = impl_->final_tap;
            peers_.push_back(std::move(impl));
        }
    }
}

Executor::~Executor() {
    // Each rank's buffers go with its device current, after its stream's work.
    for (std::size_t r = peers_.size(); r > 0; --r) {
        const RankBinding bind(peers_[r - 1]->device, r);
        peers_[r - 1].reset();
    }
    if (team_ && impl_) {
        const RankBinding bind(impl_->device, 0);
        impl_.reset();
    }
}

template <typename Work>
void Executor::each_rank(Work&& work, bool parallel) {
    if (!team_) {
        work(*impl_);
        return;
    }
    if (parallel) {
        team_->run([&](std::size_t r) {
            work(r == 0 ? *impl_ : *peers_[r - 1]);
            team_->join(r);
        });
        return;
    }
    for (std::size_t r = 0; r <= peers_.size(); ++r) {
        const RankBinding bind(impl_->device, r);
        work(r == 0 ? *impl_ : *peers_[r - 1]);
    }
    team_->serial_join();
}

const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

bool Executor::int8_prompts() const noexcept {
    return impl_->int8_prompts || std::any_of(peers_.begin(), peers_.end(),
                                              [](const auto& peer) { return peer->int8_prompts; });
}

std::span<const std::pair<std::uint32_t, double>> Executor::shared_round_seconds() const noexcept {
    return impl_->shared_round_seconds;
}

std::span<const std::pair<std::uint32_t, double>> Executor::tree_round_seconds() const noexcept {
    return impl_->tree_round_seconds;
}

ExecutorMemory Executor::rank_memory(std::size_t rank) const {
    const Impl& impl = rank == 0 ? *impl_ : *peers_.at(rank - 1);
    const KvPagePool* pages = impl.pages.get();
    ExecutorMemory memory{.kv_bytes            = impl.kv_bytes,
                          .kv_backed_bytes     = impl.kv_bytes,
                          .kv_grows            = false,
                          .kv_pages            = pages ? pages->pages() : 0,
                          .kv_page_bytes       = pages ? pages->page_bytes() : 0,
                          .kv_page_positions   = pages ? pages->positions(0) : 0,
                          .workspace_bytes     = 0,
                          .drafter_bytes       = impl.spine ? impl.spine->device_bytes() : 0,
                          .vision_encode_bytes = impl.vision_workspace_bytes + impl.media_io_bytes,
                          .vision_window_bytes = impl.tower ? impl.tower->window_bytes() : 0,
                          .vision_pinned_bytes = impl.tower ? impl.tower->pinned_bytes() : 0};
    memory.workspace_bytes = impl.workspace_bytes + impl.media_io_bytes + impl.mask_full.bytes +
                             impl.lora_vectors.bytes + impl.lora_owners.bytes +
                             impl.lora_scales.bytes + impl.full_stage_k.bytes +
                             impl.full_stage_v.bytes +
                             (team_ ? team_->exchange().device_bytes() : 0);
    return memory;
}

ExecutorMemory Executor::memory() const noexcept {
    auto memory = rank_memory(0);
    for (std::size_t rank = 1; rank <= peers_.size(); ++rank) {
        const auto peer = rank_memory(rank);
        memory.kv_bytes += peer.kv_bytes;
        memory.kv_backed_bytes += peer.kv_backed_bytes;
        memory.workspace_bytes += peer.workspace_bytes;
        memory.vision_encode_bytes += peer.vision_encode_bytes;
        memory.drafter_bytes += peer.drafter_bytes;
    }
    return memory;
}

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    std::uint64_t bytes = impl_->image_bytes(position);
    for (const auto& peer : peers_) { bytes += peer->image_bytes(position); }
    return bytes;
}

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages, std::size_t page_bytes,
                                   std::size_t first_page) {
    if (!team_) { return impl_->save_image(sequence, at, pages, page_bytes, first_page); }
    const std::uint32_t position = at != nullptr ? at->position : impl_->positions.at(sequence);
    copy_team_image(sequence, position, pages, page_bytes, true, at != nullptr, first_page);
    return {position, at ? at->lora : impl_->lora_keys.at(sequence)};
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    const std::uint32_t tokens = impl_->image_blocks(position) * kImageBlockTokens;
    std::uint64_t bytes        = impl_->full_bytes(tokens);
    for (const auto& peer : peers_) { bytes += peer->full_bytes(tokens); }
    return bytes;
}

std::uint32_t Executor::take_image_floor(std::uint32_t sequence) {
    for (const auto& peer : peers_) { (void)peer->image_floors.take(sequence); }
    return impl_->image_floors.take(sequence);
}

void Executor::load_image(std::uint32_t sequence, const SequenceImage& image,
                          std::span<std::byte* const> pages, std::size_t page_bytes) {
    if (!team_) {
        impl_->load_image(sequence, image, pages, page_bytes);
        return;
    }
    if (image.position > impl_->options.max_context) {
        throw std::invalid_argument("muse_glimmer load_image: invalid image");
    }
    each_rank([&](Impl& impl) { impl.back(sequence, image.position); }, false);
    copy_team_image(sequence, image.position, pages, page_bytes, false, false, 0);
    each_rank(
        [&](Impl& impl) {
            impl.positions.at(sequence) = image.position;
            impl.lora_keys.at(sequence) = image.lora;
            impl.image_floors.loaded(sequence);
            impl.ring_floor.at(sequence) = image.position;
        },
        false);
}

// A team's image: each whole block rank by rank, then each rank's rest, so that the blocks stay
// the image's first bytes (image_stable_bytes()).
void Executor::copy_team_image(std::uint32_t sequence, std::uint32_t position,
                               std::span<std::byte* const> pages, std::size_t page_bytes,
                               bool save, bool checkpoint, std::size_t first_page) {
    if (page_bytes == 0 ||
        pages.size() < (image_bytes(position) + page_bytes - 1) / page_bytes) {
        throw std::invalid_argument("muse_glimmer image: pages do not hold the image");
    }
    std::size_t at  = 0;
    const auto part = [&](std::optional<std::uint32_t> block) {
        for (std::size_t r = 0; r <= peers_.size(); ++r) {
            const RankBinding bind(impl_->device, r);
            Impl& impl = r == 0 ? *impl_ : *peers_[r - 1];
            at = impl.copy_image_part(sequence, position, block, pages, page_bytes, save,
                                      checkpoint, first_page, at);
        }
    };
    try {
        for (std::uint32_t block = 0; block < impl_->image_blocks(position); ++block) {
            part(block);
        }
        part(std::nullopt);
    } catch (const HostCopyRefused&) {
        // The store gives the pages back once rank 0's stream is empty: it waits for the others.
        team_->serial_join();
        throw;
    }
    team_->serial_join();
}

void Executor::reset(std::uint32_t sequence, bool keep_pages) {
    each_rank(
        [&](Impl& impl) {
            impl.positions.at(sequence) = 0;
            impl.image_floors.lower(sequence, 0);
            impl.ring_floor.at(sequence) = 0;
            impl.clear_media(sequence);
            if (!keep_pages) { impl.trim_pages(sequence, 0); }
        },
        false);
}

bool Executor::paged_kv() const noexcept { return impl_->pages != nullptr; }

std::uint32_t Executor::kv_pool_pages() const noexcept {
    return impl_->pages ? impl_->pages->pages() : 0;
}

std::uint32_t Executor::pages_for(std::uint32_t sequence, std::uint32_t tokens) const {
    return impl_->pages->pages_for(sequence, tokens);
}

std::uint32_t Executor::held_pages(std::uint32_t sequence) const {
    return impl_->pages ? impl_->pages->held(sequence) : 0;
}

// The attending ranks' pools hold the same pages (as many KV heads each, one budget), so they
// grant a reservation together.
bool Executor::reserve_pages(std::uint32_t sequence, std::uint32_t tokens) {
    // require_sequence() established that the entire context fits. With no other
    // sequence, the admission grant owns the whole pool. Back only what is written
    // (including image restores and verification rows), on demand in Impl::back().
    if (!team_ && impl_->loan_limit && impl_->options.sequences == 1 && sequence == 0 &&
        tokens <= impl_->options.max_context) { return true; }
    bool held = true;
    each_rank(
        [&](Impl& impl) {
            if (impl.pages) { held = impl.pages->reserve(sequence, tokens, impl.stream) && held; }
        },
        false);
    return held;
}

void Executor::trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
    each_rank([&](Impl& impl) { impl.trim_pages(sequence, tokens); }, false);
}

void Executor::set_media(std::uint32_t sequence, const qwen3_5::PreparedPromptData& prompt) {
    each_rank([&](Impl& impl) { impl.set_media(sequence, prompt); }, false);
}

double Executor::vision_seconds(std::uint32_t sequence) const {
    return impl_->vision_seconds(sequence);
}

std::uint32_t Executor::position(std::uint32_t sequence) const {
    return impl_->positions.at(sequence);
}

void Executor::set_lora(std::uint32_t slot, std::span<const float> scales,
                        std::array<std::uint64_t, 2> key) {
    if (!impl_->options.lora) { return; }
    const auto& factors = impl_->options.lora->factors;
    std::array<float, kMaximumLoraAdapters> row{};
    if (scales.size() < factors.size()) {
        throw std::invalid_argument("Muse Glimmer: missing LoRA scales");
    }
    for (std::size_t i = 0; i < factors.size(); ++i) { row[i] = scales[i] * factors[i]; }
    each_rank(
        [&](Impl& impl) {
            impl.lora_keys.at(slot) = key;
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<float*>(impl.lora_scales.p) + slot * factors.size(), row.data(),
                factors.size() * sizeof(float), cudaMemcpyHostToDevice, impl.stream));
        },
        false);
}

std::array<std::uint64_t, 2> Executor::lora_key(std::uint32_t slot) const {
    return impl_->lora_keys.at(slot);
}

void Executor::warm_up() {
    each_rank([](Impl& impl) { impl.warm_up(); }, true);
}

std::uint32_t Executor::prompt_step() const noexcept { return impl_->prompt_step(); }

bool Executor::forward_checkpoint(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                                  std::uint32_t first, bool logits, SequenceSnapshot& at) {
    if (team_) { return false; }
    const RankBinding bind(impl_->device, 0);
    return impl_->forward_checkpoint(sequence, tokens, first, logits, at);
}

void Executor::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, std::uint32_t state_at) {
    each_rank([&](Impl& impl) { impl.forward(sequence, tokens, logit_rows, {}, 0, state_at); },
              true);
}

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    each_rank([&](Impl& impl) { impl.score(sequence, tokens, first_row, take); }, true);
}

void Executor::forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                                std::span<const std::uint32_t> lengths) {
    each_rank(
        [&](Impl& impl) {
            impl.forward(sequence, tokens, static_cast<std::uint32_t>(lengths.size()), lengths);
        },
        true);
}

void Executor::forward_prompt_branches(std::uint32_t sequence,
                                       std::span<const std::int32_t> prompt,
                                       std::span<const std::int32_t> tokens,
                                       std::span<const std::uint32_t> lengths) {
    std::vector<std::int32_t> chunk(prompt.begin(), prompt.end());
    chunk.insert(chunk.end(), tokens.begin(), tokens.end());
    each_rank(
        [&](Impl& impl) {
            impl.forward(sequence, chunk, static_cast<std::uint32_t>(lengths.size()), lengths,
                         static_cast<std::uint32_t>(prompt.size()));
        },
        true);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) {
    each_rank([&](Impl& impl) { impl.forward_pieces(pieces); }, true);
}

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens) {
    each_rank([&](Impl& impl) { impl.decode(sequences, tokens); }, true);
}

Tensor Executor::logits(std::uint32_t rows) const {
    if (rows == 0 || rows > kMaxLogitRows) {
        throw std::invalid_argument("muse_glimmer logits: invalid row count");
    }
    return Tensor(impl_->logits_bf16.p, DType::BF16,
                  {impl_->vocab, static_cast<std::int32_t>(rows)});
}

cudaStream_t Executor::head_stream() const noexcept { return impl_->stream; }

std::uint32_t Executor::draft_tokens() const noexcept { return impl_->options.draft_tokens; }

std::uint32_t Executor::verify_tokens() const noexcept { return impl_->verify_drafts; }

void Executor::draft_tree(std::int32_t anchor, std::uint32_t depth, dspine::ProposalTree& tree,
                          std::span<std::int32_t> greedy) {
    const std::uint32_t slot = 0;
    impl_->draft({&slot, 1}, {&anchor, 1}, depth, greedy, {}, {}, &tree);
}

void Executor::verify_tree(std::span<const std::int32_t> tokens, const dspine::ProposalTree& tree) {
    const std::uint32_t slot = 0;
    impl_->verify({&slot, 1}, tokens, {}, &tree);
}

void Executor::compact_tree(std::span<const std::int32_t> path) {
    kernels::TreeCommit a{};
    if (!impl_->options.draft_tree || impl_->verify_widths.size() != 1 || path.empty() ||
        path.front() != 0 || path.size() > std::size(a.path) ||
        path.back() >= int(impl_->verify_widths.front()) || impl_->layers.size() > std::size(a.layers)) {
        throw std::invalid_argument("invalid tree path");
    }
    impl_->spine->compact_features(path, impl_->stream);
    if (path.back() + 1 == int(path.size())) { return; }
    a.base = int(impl_->positions[0]);
    a.count = int(path.size());
    a.heads = impl_->kv_heads;
    std::copy(path.begin(), path.end(), a.path);
    kernels::QuantTreeCommit qa{};
    qa.base = a.base;
    qa.count = a.count;
    qa.heads = a.heads;
    std::copy(path.begin(), path.end(), qa.path);
    for (const auto& layer : impl_->layers) {
        if (layer.full && impl_->kv.quantized()) {
            qa.layers[qa.blocks++] = {layer.k_plane, layer.v_plane};
        } else {
            a.layers[a.blocks++] = {static_cast<__half*>(layer.k.p), static_cast<__half*>(layer.v.p),
                                    layer.head_stride, layer.ring};
        }
    }
    kernels::compact_tree(a, impl_->stream);
    kernels::compact_tree_quantized(qa, impl_->stream);
}

void Executor::verify(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens, std::span<const std::uint32_t> widths) {
    each_rank([&](Impl& impl) { impl.verify(sequences, tokens, widths); }, true);
}

void Executor::commit(std::span<const std::uint32_t> sequences,
                      std::span<const std::uint32_t> kept) {
    each_rank([&](Impl& impl) { impl.commit(sequences, kept); }, false);
}

void Executor::draft(std::span<const std::uint32_t> sequences,
                     std::span<const std::int32_t> anchors, std::uint32_t k,
                     std::span<std::int32_t> drafts, std::span<float> confidence,
                     std::span<const ops::SamplingConfig> samplers) {
    if (team_ && !impl_->model.head_divided()) {
        const RankBinding bind(impl_->device, 0);
        impl_->draft(sequences, anchors, k, drafts, confidence, samplers);
        return;
    }
    each_rank([&](Impl& impl) { impl.draft(sequences, anchors, k, drafts, confidence, samplers); },
              true);
}

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    each_rank([&](Impl& impl) { impl.snapshot(sequence, out); }, false);
}

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& from) {
    each_rank([&](Impl& impl) { impl.restore(sequence, from); }, false);
}

std::uint32_t Executor::rewind_reach(std::uint32_t sequence, std::uint32_t position) const {
    return impl_->rewind_reach(sequence, position);
}

bool Executor::rewind(std::uint32_t sequence, std::uint32_t tokens) {
    bool rewound = true;
    each_rank([&](Impl& impl) { rewound = impl.rewind(sequence, tokens) && rewound; }, false);
    return rewound;
}

} // namespace ninfer::models::muse_glimmer
