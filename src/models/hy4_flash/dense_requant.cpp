#include "models/hy4_flash/dense_requant.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace ninfer::models::hy4_flash {

namespace {

constexpr std::size_t kMatrixAlign = 512;
constexpr std::size_t kMatrixTail  = 512; // matches model.cpp kRowTail for GGUF vector kernels
constexpr int kQk8_0               = 32;
constexpr int kQkK                 = 256;
constexpr float kGroupMaxEps       = 1e-15F;

#pragma pack(push, 1)
struct BlockQ8_0 {
    std::uint16_t d;
    std::int8_t qs[kQk8_0];
};
struct BlockQ6_K {
    std::uint8_t ql[kQkK / 2];
    std::uint8_t qh[kQkK / 4];
    std::int8_t scales[kQkK / 16];
    std::uint16_t d;
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4_flash dense_requant: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

[[nodiscard]] inline float bf16_to_float(std::uint16_t bits) noexcept {
    const std::uint32_t wide = std::uint32_t(bits) << 16;
    float out;
    std::memcpy(&out, &wide, sizeof(out));
    return out;
}

[[nodiscard]] inline float half_to_float(std::uint16_t h) noexcept {
    const std::uint32_t sign = (std::uint32_t(h & 0x8000U)) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    std::uint32_t f          = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            // Subnormal half -> normalized float
            std::uint32_t m = mant;
            int e           = -14;
            while ((m & 0x0400U) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            f = sign | (std::uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000U | (mant << 13);
    } else {
        f = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// FP32 -> IEEE FP16 round-to-nearest-even (adapted from schlambos/ninfer-nemochonk-3090 3b5e0162b).
[[nodiscard]] inline std::uint16_t float_to_half(float value) noexcept {
    std::uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    const std::uint32_t sign = (x & 0x80000000U) >> 16;
    int exponent             = int((x >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t mantissa   = x & 0x7FFFFFU;
    if (exponent >= 31) { return static_cast<std::uint16_t>(sign | 0x7C00U); }
    if (exponent <= 0) {
        if (exponent < -10) { return static_cast<std::uint16_t>(sign); }
        mantissa |= 0x800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exponent);
        const std::uint32_t add   = ((1U << (shift - 1)) - 1U) + ((mantissa >> shift) & 1U);
        return static_cast<std::uint16_t>(sign | ((mantissa + add) >> shift));
    }
    const std::uint32_t add = 0xFFFU + ((mantissa >> 13) & 1U);
    return static_cast<std::uint16_t>(sign | ((std::uint32_t(exponent) << 10) + ((mantissa + add) >> 13)));
}

[[nodiscard]] inline int nearest_int(float fval) noexcept {
    float val = fval + 12582912.0F;
    int i;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007FFFFF) - 0x00400000;
}

// Ported from llama.cpp/ggml/src/ggml-quants.c:637 (MIT) — RMSE-optimal uniform quantizer.
float make_qx_quants(int n, int nmax, const float* __restrict__ x, std::int8_t* __restrict__ L) noexcept {
    float max  = 0.0F;
    float amax = 0.0F;
    for (int i = 0; i < n; ++i) {
        const float ax = std::fabs(x[i]);
        if (ax > amax) {
            amax = ax;
            max  = x[i];
        }
    }
    if (amax < kGroupMaxEps) {
        for (int i = 0; i < n; ++i) { L[i] = 0; }
        return 0.0F;
    }
    float iscale = -float(nmax) / max;
    float sumlx  = 0.0F;
    float suml2  = 0.0F;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * x[i]);
        l     = std::max(-nmax, std::min(nmax - 1, l));
        L[i]  = static_cast<std::int8_t>(l + nmax);
        const float w = x[i] * x[i]; // rmse_type == 1
        sumlx += w * x[i] * float(l);
        suml2 += w * float(l * l);
    }
    float scale = suml2 > 0.0F ? sumlx / suml2 : 0.0F;
    float best  = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) { continue; }
        iscale = -(float(nmax) + 0.1F * float(is)) / max;
        sumlx  = 0.0F;
        suml2  = 0.0F;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * x[i]);
            l     = std::max(-nmax, std::min(nmax - 1, l));
            const float w = x[i] * x[i];
            sumlx += w * x[i] * float(l);
            suml2 += w * float(l * l);
        }
        if (suml2 > 0.0F && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; ++i) {
                int l = nearest_int(iscale * x[i]);
                L[i]  = static_cast<std::int8_t>(nmax + std::max(-nmax, std::min(nmax - 1, l)));
            }
            scale = sumlx / suml2;
            best  = scale * sumlx;
        }
    }
    return scale;
}

// Ported from llama.cpp/ggml/src/ggml-quants.c:1879 (MIT).
void quantize_row_q6_k(const float* __restrict__ x, BlockQ6_K* __restrict__ y, int cols) noexcept {
    const int nb = cols / kQkK;
    std::int8_t L[kQkK];
    float scales[kQkK / 16];

    for (int i = 0; i < nb; ++i) {
        float max_scale     = 0.0F;
        float max_abs_scale = 0.0F;
        for (int ib = 0; ib < kQkK / 16; ++ib) {
            const float scale     = make_qx_quants(16, 32, x + 16 * ib, L + 16 * ib);
            scales[ib]            = scale;
            const float abs_scale = std::fabs(scale);
            if (abs_scale > max_abs_scale) {
                max_abs_scale = abs_scale;
                max_scale     = scale;
            }
        }
        if (max_abs_scale < kGroupMaxEps) {
            std::memset(&y[i], 0, sizeof(BlockQ6_K));
            y[i].d = float_to_half(0.0F);
            x += kQkK;
            continue;
        }
        const float iscale = -128.0F / max_scale;
        y[i].d             = float_to_half(1.0F / iscale);
        for (int ib = 0; ib < kQkK / 16; ++ib) {
            const int sc    = std::max(-128, std::min(127, nearest_int(iscale * scales[ib])));
            y[i].scales[ib] = static_cast<std::int8_t>(sc);
        }
        const float d_super = half_to_float(y[i].d);
        for (int j = 0; j < kQkK / 16; ++j) {
            const float d = d_super * float(y[i].scales[j]);
            if (d == 0.0F) { continue; }
            const float inv_d = 1.0F / d;
            for (int ii = 0; ii < 16; ++ii) {
                int l            = nearest_int(x[16 * j + ii] * inv_d);
                l                = std::max(-32, std::min(31, l));
                L[16 * j + ii]   = static_cast<std::int8_t>(l + 32);
            }
        }
        std::uint8_t* __restrict__ ql = y[i].ql;
        std::uint8_t* __restrict__ qh = y[i].qh;
        for (int j = 0; j < kQkK; j += 128) {
            for (int l = 0; l < 32; ++l) {
                const std::uint8_t q1 = static_cast<std::uint8_t>(L[j + l + 0] & 0xF);
                const std::uint8_t q2 = static_cast<std::uint8_t>(L[j + l + 32] & 0xF);
                const std::uint8_t q3 = static_cast<std::uint8_t>(L[j + l + 64] & 0xF);
                const std::uint8_t q4 = static_cast<std::uint8_t>(L[j + l + 96] & 0xF);
                ql[l + 0]             = static_cast<std::uint8_t>(q1 | (q3 << 4));
                ql[l + 32]            = static_cast<std::uint8_t>(q2 | (q4 << 4));
                qh[l] = static_cast<std::uint8_t>(
                    (L[j + l + 0] >> 4) | ((L[j + l + 32] >> 4) << 2) |
                    ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
            }
            ql += 64;
            qh += 32;
        }
        x += kQkK;
    }
}

// Ported from llama.cpp/ggml/src/ggml-quants.c:273 (MIT).
void quantize_row_q8_0(const float* __restrict__ x, BlockQ8_0* __restrict__ y, int cols) noexcept {
    const int nb = cols / kQk8_0;
    for (int i = 0; i < nb; ++i) {
        const float* xb = x + i * kQk8_0;
        float amax      = 0.0F;
        for (int j = 0; j < kQk8_0; ++j) {
            const float ax = std::fabs(xb[j]);
            if (ax > amax) { amax = ax; }
        }
        const float d  = amax / 127.0F;
        const float id = d > 0.0F ? (1.0F / d) : 0.0F;
        y[i].d         = float_to_half(d);
        for (int j = 0; j < kQk8_0; ++j) {
            const int q = std::max(-127, std::min(127, int(std::round(xb[j] * id))));
            y[i].qs[j]  = static_cast<std::int8_t>(q);
        }
    }
}

void dequantize_row_q8_0(const BlockQ8_0* __restrict__ src, float* __restrict__ dst, int cols) noexcept {
    const int nb = cols / kQk8_0;
    for (int i = 0; i < nb; ++i) {
        const float d = half_to_float(src[i].d);
        for (int j = 0; j < kQk8_0; ++j) {
            dst[i * kQk8_0 + j] = d * float(src[i].qs[j]);
        }
    }
}

void dequantize_row_bf16(const std::uint16_t* __restrict__ src, float* __restrict__ dst, int cols) noexcept {
    for (int j = 0; j < cols; ++j) { dst[j] = bf16_to_float(src[j]); }
}

void dequantize_row_q6_k(const BlockQ6_K* __restrict__ src, float* __restrict__ dst, int cols) noexcept {
    const int nb = cols / kQkK;
    for (int i = 0; i < nb; ++i) {
        const float d             = half_to_float(src[i].d);
        const std::uint8_t* ql    = src[i].ql;
        const std::uint8_t* qh    = src[i].qh;
        const std::int8_t* sc     = src[i].scales;
        for (int n = 0; n < kQkK; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is       = l / 16;
                const std::int8_t q1 = static_cast<std::int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const std::int8_t q2 = static_cast<std::int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const std::int8_t q3 = static_cast<std::int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const std::int8_t q4 = static_cast<std::int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                dst[l + 0]  = d * float(sc[is + 0]) * float(q1);
                dst[l + 32] = d * float(sc[is + 2]) * float(q2);
                dst[l + 64] = d * float(sc[is + 4]) * float(q3);
                dst[l + 96] = d * float(sc[is + 6]) * float(q4);
            }
            dst += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void verify_first_row(const float* ref, const std::byte* packed, QType dst_qtype, int cols,
                      const std::string& name) {
    std::vector<float> rec(static_cast<std::size_t>(cols));
    if (dst_qtype == QType::GGUF_Q6_K) {
        dequantize_row_q6_k(reinterpret_cast<const BlockQ6_K*>(packed), rec.data(), cols);
    } else {
        dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(packed), rec.data(), cols);
    }
    double dot = 0.0, nr = 0.0, nq = 0.0;
    for (int j = 0; j < cols; ++j) {
        if (!std::isfinite(rec[std::size_t(j)])) {
            throw std::runtime_error("hy4_flash dense_requant: non-finite value in " + name);
        }
        dot += double(ref[j]) * double(rec[std::size_t(j)]);
        nr += double(ref[j]) * double(ref[j]);
        nq += double(rec[std::size_t(j)]) * double(rec[std::size_t(j)]);
    }
    if (nr > 1e-12) {
        const double cos_sim = dot / std::sqrt(nr * nq);
        if (cos_sim < 0.995) {
            throw std::runtime_error("hy4_flash dense_requant: round-trip cosine check failed on " +
                                     name + " (cos=" + std::to_string(cos_sim) + ")");
        }
    }
}

std::int64_t row_bytes_for(QType qtype, int cols) {
    if (qtype == QType::BF16) { return std::int64_t(cols) * 2; }
    const auto blk = gguf_block_shape(qtype);
    if (blk.elements == 0 || (cols % int(blk.elements)) != 0) {
        throw std::invalid_argument("hy4_flash dense_requant: cols not divisible by block size");
    }
    return std::int64_t(cols / int(blk.elements)) * std::int64_t(blk.bytes);
}

std::size_t align_up(std::size_t v, std::size_t a) noexcept { return (v + a - 1) & ~(a - 1); }

void pread_all(int fd, void* dst, std::size_t bytes, std::uint64_t offset, const std::string& path) {
#if defined(__linux__)
    auto* p       = static_cast<std::byte*>(dst);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, p + done, bytes - done, static_cast<off_t>(offset + done));
        if (n <= 0) {
            throw std::runtime_error("hy4_flash dense_requant: short pread on " + path);
        }
        done += static_cast<std::size_t>(n);
    }
#else
    (void)fd; (void)dst; (void)bytes; (void)offset;
    throw std::runtime_error("hy4_flash dense_requant: unsupported OS for " + path);
#endif
}

} // namespace

int dense_q6k_level() noexcept {
    const char* env = std::getenv("NINFER_HY4_DENSE_Q6K");
    if (!env || !env[0] || env[0] == '0') { return 0; }
    const int v = std::atoi(env);
    return (v >= 2) ? 2 : (v == 1 ? 1 : 0);
}

HeadQuantMode head_quant_mode() noexcept {
    const char* env = std::getenv("NINFER_HY4_HEAD_QUANT");
    if (!env || !env[0]) { return HeadQuantMode::None; }
    std::string s(env);
    for (char& c : s) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }
    if (s == "q8_0" || s == "q8" || s == "8") { return HeadQuantMode::Q8_0; }
    if (s == "q6_k" || s == "q6k" || s == "q6" || s == "6") { return HeadQuantMode::Q6_K; }
    return HeadQuantMode::None;
}

QType head_quant_qtype(HeadQuantMode mode) noexcept {
    switch (mode) {
    case HeadQuantMode::Q8_0: return QType::GGUF_Q8_0;
    case HeadQuantMode::Q6_K: return QType::GGUF_Q6_K;
    default: return QType::BF16;
    }
}

const char* head_quant_name(HeadQuantMode mode) noexcept {
    switch (mode) {
    case HeadQuantMode::Q8_0: return "q8_0";
    case HeadQuantMode::Q6_K: return "q6_k";
    default: return "0";
    }
}

DenseRequantPool::~DenseRequantPool() {
    if (device_base_ != nullptr) {
        (void)cudaFree(device_base_);
        device_base_ = nullptr;
    }
}

DenseRequantPool::DenseRequantPool(DenseRequantPool&& other) noexcept
    : device_base_(std::exchange(other.device_base_, nullptr)),
      total_bytes_(std::exchange(other.total_bytes_, 0)),
      matrices_(std::move(other.matrices_)) {}

DenseRequantPool& DenseRequantPool::operator=(DenseRequantPool&& other) noexcept {
    if (this != &other) {
        if (device_base_ != nullptr) { (void)cudaFree(device_base_); }
        device_base_ = std::exchange(other.device_base_, nullptr);
        total_bytes_ = std::exchange(other.total_bytes_, 0);
        matrices_    = std::move(other.matrices_);
    }
    return *this;
}

DenseRequantPool DenseRequantPool::pack_all(const std::vector<RequantSource>& sources) {
    DenseRequantPool pool;
    if (sources.empty()) { return pool; }

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Lay out one contiguous aligned GPU buffer (zero fragmentation + 512B GGUF row tail each).
    std::vector<std::size_t> offsets(sources.size(), 0);
    std::size_t total_dst_bytes = 0;
    std::uint64_t total_src_bytes = 0;
    pool.matrices_.resize(sources.size());

    for (std::size_t i = 0; i < sources.size(); ++i) {
        const auto& s          = sources[i];
        const auto dst_rb      = row_bytes_for(s.dst_qtype, s.cols);
        const std::size_t dsz  = std::size_t(s.rows) * std::size_t(dst_rb);
        offsets[i]             = total_dst_bytes;
        total_dst_bytes        = align_up(total_dst_bytes + dsz + kMatrixTail, kMatrixAlign);
        total_src_bytes += s.src_bytes;

        auto& m        = pool.matrices_[i];
        m.name         = s.name;
        m.qtype        = s.dst_qtype;
        m.rows         = s.rows;
        m.cols         = s.cols;
        m.row_bytes    = dst_rb;
        m.device_bytes = dsz;
    }

    void* dev_ptr = nullptr;
    check_cuda(cudaMalloc(&dev_ptr, total_dst_bytes), "cudaMalloc dense_requant pool");
    pool.device_base_ = static_cast<std::byte*>(dev_ptr);
    pool.total_bytes_ = total_dst_bytes;
    for (std::size_t i = 0; i < sources.size(); ++i) {
        pool.matrices_[i].device_ptr = pool.device_base_ + offsets[i];
    }

    // 2. Cache read-only file descriptors across sources.
    std::unordered_map<std::string, int> fds;
    struct FdCloser {
        std::unordered_map<std::string, int>& m;
        ~FdCloser() {
#if defined(__linux__)
            for (auto& kv : m) {
                if (kv.second >= 0) { ::close(kv.second); }
            }
#endif
        }
    } fd_closer{fds};

    auto get_fd = [&](const std::filesystem::path& p) -> int {
        const std::string key = p.string();
        auto it               = fds.find(key);
        if (it != fds.end()) { return it->second; }
#if defined(__linux__)
        const int fd = ::open(key.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw std::runtime_error("hy4_flash dense_requant: cannot open " + key);
        }
        fds.emplace(key, fd);
        return fd;
#else
        throw std::runtime_error("hy4_flash dense_requant: Linux required");
#endif
    };

    const unsigned hw_threads = std::thread::hardware_concurrency();
    const int n_threads       = std::max(1, std::min<int>(16, hw_threads ? int(hw_threads) : 8));

    constexpr std::size_t kChunkSrcBudget = 32ULL << 20; // <= 32 MiB host read staging
    std::vector<std::byte> h_src;
    std::vector<std::byte> h_dst;
    bool checked_q6k = false;
    bool checked_q80 = false;

    for (std::size_t idx = 0; idx < sources.size(); ++idx) {
        const auto& s         = sources[idx];
        auto& m               = pool.matrices_[idx];
        const int fd          = get_fd(s.file_path);
        const auto src_rb     = row_bytes_for(s.src_qtype, s.cols);
        const auto dst_rb     = m.row_bytes;
        const int chunk_rows  = std::max(1, std::min<int>(s.rows, int(kChunkSrcBudget / std::size_t(src_rb))));

        h_src.resize(std::size_t(chunk_rows) * std::size_t(src_rb));
        h_dst.resize(std::size_t(chunk_rows) * std::size_t(dst_rb));

        for (int r0 = 0; r0 < s.rows; r0 += chunk_rows) {
            const int rc              = std::min(chunk_rows, s.rows - r0);
            const std::size_t s_bytes = std::size_t(rc) * std::size_t(src_rb);
            const std::size_t d_bytes = std::size_t(rc) * std::size_t(dst_rb);
            const std::uint64_t foff  = s.file_offset + std::uint64_t(r0) * std::uint64_t(src_rb);

            pread_all(fd, h_src.data(), s_bytes, foff, s.file_path.string());
#if defined(__linux__)
            (void)::posix_fadvise(fd, static_cast<off_t>(foff), static_cast<off_t>(s_bytes),
                                  POSIX_FADV_DONTNEED);
#endif

            const int use_t = (rc >= 64) ? std::min(n_threads, rc) : 1;
            auto worker = [&](int tid) {
                const int b0 = (rc * tid) / use_t;
                const int b1 = (rc * (tid + 1)) / use_t;
                std::vector<float> frow(static_cast<std::size_t>(s.cols));
                for (int r = b0; r < b1; ++r) {
                    const std::byte* sp = h_src.data() + std::size_t(r) * std::size_t(src_rb);
                    std::byte* dp       = h_dst.data() + std::size_t(r) * std::size_t(dst_rb);
                    if (s.src_qtype == QType::GGUF_Q8_0) {
                        dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(sp), frow.data(), s.cols);
                    } else if (s.src_qtype == QType::BF16) {
                        dequantize_row_bf16(reinterpret_cast<const std::uint16_t*>(sp), frow.data(), s.cols);
                    } else {
                        throw std::runtime_error("hy4_flash dense_requant: unsupported source qtype");
                    }
                    if (s.dst_qtype == QType::GGUF_Q6_K) {
                        quantize_row_q6_k(frow.data(), reinterpret_cast<BlockQ6_K*>(dp), s.cols);
                    } else if (s.dst_qtype == QType::GGUF_Q8_0) {
                        quantize_row_q8_0(frow.data(), reinterpret_cast<BlockQ8_0*>(dp), s.cols);
                    } else {
                        throw std::runtime_error("hy4_flash dense_requant: unsupported target qtype");
                    }
                    if (tid == 0 && r == 0 && r0 == 0) {
                        if (s.dst_qtype == QType::GGUF_Q6_K && !checked_q6k) {
                            verify_first_row(frow.data(), dp, s.dst_qtype, s.cols, s.name);
                            checked_q6k = true;
                        } else if (s.dst_qtype == QType::GGUF_Q8_0 && !checked_q80) {
                            verify_first_row(frow.data(), dp, s.dst_qtype, s.cols, s.name);
                            checked_q80 = true;
                        }
                    }
                }
            };

            if (use_t == 1) {
                worker(0);
            } else {
                std::vector<std::thread> threads;
                threads.reserve(std::size_t(use_t));
                for (int t = 0; t < use_t; ++t) { threads.emplace_back(worker, t); }
                for (auto& th : threads) { th.join(); }
            }

            check_cuda(cudaMemcpy(m.device_ptr + std::size_t(r0) * std::size_t(dst_rb),
                                  h_dst.data(), d_bytes, cudaMemcpyHostToDevice),
                       "cudaMemcpy requant chunk");
        }
        check_cuda(cudaMemset(m.device_ptr + m.device_bytes, 0, kMatrixTail),
                   "cudaMemset requant tail");
    }

    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double src_mib  = double(total_src_bytes) / 1048576.0;
    const double dst_mib  = double(total_dst_bytes) / 1048576.0;
    std::fprintf(stderr,
                 "hy4_flash: dense_requant packed %zu matrices (dense_q6k=%d, head=%s): "
                 "%.1f MiB -> %.1f MiB (saved %.1f MiB vs raw) in %.2f s (%d threads)\n",
                 sources.size(), dense_q6k_level(), head_quant_name(head_quant_mode()), src_mib,
                 dst_mib, src_mib - dst_mib, secs, n_threads);
    return pool;
}

} // namespace ninfer::models::hy4_flash
