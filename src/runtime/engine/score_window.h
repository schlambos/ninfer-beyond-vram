#pragma once

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "ninfer/base.h"
#include "ninfer/ops/target_logprobs.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

namespace ninfer::runtime {
namespace detail {

// Diagnostic only: NINFER_KLD_DUMP names a file of raw full-vocabulary logits rows. Each record is
// {uint64 ordinal, int32 target, uint32 vocab, uint32 source_dtype, float32 logits[vocab]}; the
// source values are converted exactly from BF16 or copied from FP32. The comparator, not the
// engine, computes log-softmax and KL in double precision. NINFER_KLD_MAX_ROWS bounds a run.
class KldDump {
public:
    KldDump() {
        if (const char* path = std::getenv("NINFER_KLD_DUMP")) {
            enabled_ = true;
            file_    = std::fopen(path, "wb");
            if (file_ == nullptr) {
                throw std::runtime_error(std::string("NINFER_KLD_DUMP: cannot open ") + path);
            }
            std::fwrite("NINFERKLD1\n", 1, 11, file_);
        }
        if (const char* limit = std::getenv("NINFER_KLD_MAX_ROWS")) {
            limit_ = std::strtoull(limit, nullptr, 10);
        }
    }
    ~KldDump() {
        if (file_ != nullptr) { std::fclose(file_); }
    }
    bool enabled() const noexcept { return enabled_; }
    void write(std::int32_t target, const Tensor& logits, int column, std::int32_t domain,
               cudaStream_t stream) {
        if (!enabled_) { return; }
        std::lock_guard lock(mu_);
        if (limit_ != 0 && rows_ >= limit_) { return; }
        const std::size_t element = logits.dtype == DType::BF16 ? 2 : 4;
        const std::size_t physical = std::size_t(logits.ne[0]);
        const std::size_t bytes    = std::size_t(domain) * element;
        std::vector<std::uint8_t> raw(bytes);
        const auto* source = static_cast<const std::uint8_t*>(logits.data) +
                             std::size_t(column) * physical * element;
        CUDA_CHECK(cudaMemcpyAsync(raw.data(), source, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        std::vector<float> values(static_cast<std::size_t>(domain));
        if (logits.dtype == DType::BF16) {
            for (std::int32_t i = 0; i < domain; ++i) {
                std::uint16_t bits;
                std::memcpy(&bits, raw.data() + std::size_t(i) * 2, 2);
                const std::uint32_t wide = std::uint32_t(bits) << 16;
                std::memcpy(&values[std::size_t(i)], &wide, 4);
            }
        } else {
            std::memcpy(values.data(), raw.data(), bytes);
        }
        const std::uint64_t ordinal = rows_++;
        const std::uint32_t vocab   = std::uint32_t(domain);
        const std::uint32_t dtype   = logits.dtype == DType::BF16 ? 1U : 2U;
        std::fwrite(&ordinal, sizeof(ordinal), 1, file_);
        std::fwrite(&target, sizeof(target), 1, file_);
        std::fwrite(&vocab, sizeof(vocab), 1, file_);
        std::fwrite(&dtype, sizeof(dtype), 1, file_);
        std::fwrite(values.data(), sizeof(float), values.size(), file_);
        if ((rows_ & 15U) == 0) { std::fflush(file_); }
    }

private:
    bool enabled_ = false;
    std::FILE* file_ = nullptr;
    std::uint64_t rows_ = 0, limit_ = 0;
    std::mutex mu_;
};

inline KldDump& kld_dump() {
    static KldDump dump;
    return dump;
}

} // namespace detail

// The log-probabilities of a window's tokens from `first_target` on, over the first `domain`
// vocabulary rows, from sequence 0 of `executor` (reset before). `targets` and `logprobs` hold the
// rows of one head call.
template <typename Executor>
[[nodiscard]] std::vector<float> score_window(Executor& executor, std::span<const TokenId> tokens,
                                              std::uint32_t first_target, std::int32_t domain,
                                              DeviceBuffer& targets, DeviceBuffer& logprobs) {
    std::vector<float> out;
    out.reserve(tokens.size() - first_target);
    std::vector<float> host;
    // Row p's logits predict token p + 1.
    executor.score(0, tokens.first(tokens.size() - 1), first_target - 1,
                   [&](std::size_t row, const Tensor& logits) {
                       const std::int32_t rows   = logits.ne[1];
                       const auto predicted      = tokens.subspan(row + 1, std::size_t(rows));
                       const cudaStream_t stream = executor.head_stream();
                       CUDA_CHECK(cudaMemcpyAsync(targets.p, predicted.data(),
                                                  predicted.size_bytes(), cudaMemcpyHostToDevice,
                                                  stream));
                       const Tensor ids(targets.p, DType::I32, {rows});
                       Tensor result(logprobs.p, DType::FP32, {rows});
                       if (detail::kld_dump().enabled()) {
                           for (std::int32_t column = 0; column < rows; ++column) {
                               detail::kld_dump().write(predicted[std::size_t(column)], logits,
                                                        column, domain, stream);
                           }
                       }
                       ops::target_logprobs(logits, ids, domain, result, stream);
                       host.resize(std::size_t(rows));
                       CUDA_CHECK(cudaMemcpyAsync(host.data(), result.data, result.bytes(),
                                                  cudaMemcpyDeviceToHost, stream));
                       CUDA_CHECK(ninfer::wait_for_stream(stream));
                       if constexpr (requires { executor.check_experts(); }) {
                           executor.check_experts();
                       }
                       out.insert(out.end(), host.begin(), host.end());
                   });
    return out;
}

} // namespace ninfer::runtime
