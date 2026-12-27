#pragma once

// Host-only, CUDA-free step controller for RouteTrace V3 on Hy4-Flash.
//
// `Hy4FlashCore::Impl` calls this controller at the real engine step and forward entry sites;
// host tests (tests/test_route_trace_engine.cpp) drive this exact class against the real
// RouteTrace producer methods with simulated worker lag and real threads, so the phase,
// forward-width, token-counter and step-close barrier logic is tested without a GPU.
//
// Invariants:
// - Phase is resolved from the forwards actually run between begin() and end_step(), never
//   precomputed before begin_prefill() restores a stored prefix or chooses a branch path.
// - Every executor forward entry pass is declared once via the forward_* helpers below (or
//   forward_pass()), with its exact token width T so Call.pairs == T * top_k per layer.
// - end_step() runs `stream_sync` (in production `wait_for_stream(head_stream())`) BEFORE
//   emitting StepEnd, so asynchronous graph-replay delivery records of this step are emitted
//   before StepEnd; even if a late record ever arrived afterwards, RouteTrace's sequence-to-step
//   interval map still stamps its explicit owning step.

#include "core/route_trace.h"

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace ninfer {

class TraceStepController {
public:
    using Phase = route_trace_v3::Phase;
    // Per-request counters captured before and after a step.
    struct Row {
        std::size_t generated = 0;
        std::uint32_t prefilled = 0;
        std::uint32_t position = 0;
        std::uint32_t reasoning = 0;
        std::uint32_t drafted = 0;
        std::uint32_t accepted = 0;
    };

    explicit TraceStepController(RouteTrace* trace = nullptr) noexcept : trace_(trace) {}
    TraceStepController(const TraceStepController&) = delete;
    TraceStepController& operator=(const TraceStepController&) = delete;

    void reset_trace(RouteTrace* trace) noexcept { trace_ = trace; }
    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] std::uint32_t control_tokens() const noexcept { return control_; }

    void begin(Phase hint, std::uint32_t rows, std::uint64_t request,
               const std::vector<Row>& before) {
        if (trace_ == nullptr || !trace_->v3()) { return; }
        before_  = before;
        control_ = 0;
        active_  = true;
        trace_->step_begin(hint, rows, request);
    }

    // Non-trace build helper (no row snapshot needed when trace disabled).
    void begin(Phase hint, std::uint32_t rows, std::uint64_t request) {
        if (trace_ == nullptr || !trace_->v3()) { active_ = false; return; }
        std::vector<Row> one(rows, Row{});
        before_  = std::move(one);
        control_ = 0;
        active_  = true;
        trace_->step_begin(hint, rows, request);
    }

    // feed_prompt / prefill: one prompt pass of `n` tokens (after begin_prefill resolved prefix
    // restore), plus `lengths` branch passes when prompt-tail branches ride along.
    void forward_prompt(std::uint32_t prefilled_before, std::uint32_t n, std::uint32_t prompt_n,
                        std::span<const std::uint32_t> lengths = {}) {
        const Phase phase = (prefilled_before + n == prompt_n) ? Phase::PromptTail : Phase::Prefill;
        if (n > 0) { forward_pass(phase, n); }
        for (const std::uint32_t len : lengths) {
            if (len > 0) { forward_pass(phase, len); }
        }
    }

    // One packed piece of Executor::forward_pieces (each piece is its own forward_into pass).
    void forward_piece(Phase phase, std::uint32_t piece_tokens) {
        if (piece_tokens > 0) { forward_pass(phase, piece_tokens); }
    }

    // branch_step long-branch chunk (one forward of `n` tokens).
    void forward_branch_chunk(std::uint32_t n) { forward_pass(Phase::Branch, n); }

    // branch_pass / Executor::forward_branches: one forward_into pass per branch length.
    void forward_branch_lengths(std::span<const std::uint32_t> lengths) {
        for (const std::uint32_t len : lengths) {
            if (len > 0) { forward_pass(Phase::Branch, len); }
        }
    }

    void forward_decode(std::uint32_t rows) { forward_pass(Phase::Decode, rows); }
    void forward_verify(std::uint32_t tokens) { forward_pass(Phase::Verify, tokens); }
    void forward_control(std::uint32_t tokens) { forward_pass(Phase::Control, tokens); }

    void forward_pass(Phase phase, std::uint32_t width) {
        if (trace_ == nullptr || !trace_->v3()) { return; }
        trace_->forward(phase, width);
    }

    void add_control(std::uint32_t n) noexcept {
        if (active_ && trace_ != nullptr && trace_->v3()) { control_ += n; }
    }

    // Closes the step after `stream_sync` catches the compute stream up (guaranteeing worker
    // serve() trace records for this step's handshake sequences are already written).
    template <class SyncFn>
    void end_step(bool worked, const std::vector<Row>& after, SyncFn&& stream_sync) {
        if (trace_ == nullptr || !trace_->v3() || !active_) { active_ = false; return; }
        bool sync_failed = false;
        try {
            stream_sync();
        } catch (...) {
            sync_failed = true;
            trace_->abort();
        }
        RouteTrace::StepCounts counts;
        const auto up = [](std::uint64_t now, std::uint64_t was) {
            return now > was ? std::uint32_t(now - was) : 0U;
        };
        const std::size_t n = std::min(before_.size(), after.size());
        for (std::size_t i = 0; i < n; ++i) {
            counts.proposed  += up(after[i].drafted, before_[i].drafted);
            counts.accepted  += up(after[i].accepted, before_[i].accepted);
            counts.committed += up(after[i].prefilled, before_[i].prefilled) +
                                up(after[i].position, before_[i].position);
            counts.emitted   += up(after[i].generated, before_[i].generated);
            counts.reasoning += up(after[i].reasoning, before_[i].reasoning);
        }
        counts.control = control_;
        counts.visible = counts.emitted > counts.reasoning + counts.control
                             ? counts.emitted - counts.reasoning - counts.control
                             : 0;
        // Force Deferred/Idle only when no forward actually ran (RouteTrace checks its own
        // forward and call counts too and never emits a forward-less strict-phase step).
        const Phase hint = worked ? Phase::Unknown : Phase::Idle;
        trace_->step_end(hint, std::uint32_t(before_.size()), counts);
        active_ = false;
        before_.clear();
        control_ = 0;
        (void)sync_failed;
    }

    // Aborts an open step cleanly on exception: marks the capture Aborted and closes the step
    // with its consistent phase so no open step is left behind.
    void abort_step() {
        if (trace_ == nullptr || !trace_->v3()) { active_ = false; return; }
        trace_->abort();
        if (active_) {
            RouteTrace::StepCounts counts;
            trace_->step_end(Phase::Idle, std::uint32_t(before_.size()), counts);
        }
        active_ = false;
        before_.clear();
        control_ = 0;
    }

private:
    RouteTrace* trace_ = nullptr;
    bool active_ = false;
    std::uint32_t control_ = 0;
    std::vector<Row> before_;
};

} // namespace ninfer
