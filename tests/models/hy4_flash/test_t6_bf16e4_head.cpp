// T6: the BF16E4 output head, separated into what is exact and what is not.
//
//   1. The weights: every packed row, unpacked, against the raw BF16 bytes of the artifact. This
//      is the claim of an exact compressed-weight reconstruction, checked here independently of
//      the packer's own verification. A single differing bit fails the test.
//   2. The arithmetic: the fused GEMV (T <= 8) and the tiled unpack + cuBLAS (T > 8) against one
//      cuBLAS GEMM over the raw weights, for the same inputs. These are reported, never failed:
//      an exact weight round trip does not make the arithmetic equal, and how far it is from equal
//      is the finding this test exists to produce.
//
// Real-model test: exits 77 without an artifact or when the artifact carries no BF16E4 head.
#include "artifact/reader.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "models/hy4_flash/bf16e4_head.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/kernels.h"
#include "models/hy4_flash/model.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

namespace {
std::vector<std::uint16_t> read_raw(const ninfer::models::hy4_flash::Bf16E4HeadSource& src) {
    std::ifstream in(src.file_path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open the head's weight file"); }
    in.seekg(std::streamoff(src.file_offset));
    std::vector<std::uint16_t> raw(std::size_t(src.total_bytes / 2));
    in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(src.total_bytes));
    if (in.gcount() != std::streamsize(src.total_bytes)) {
        throw std::runtime_error("the head's weight file is shorter than its source says");
    }
    return raw;
}
} // namespace

int main() {
    using namespace ninfer;
    namespace hy4 = models::hy4_flash;
    const char* artifact = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    if (artifact == nullptr) {
        std::cout << "SKIP Hy4-Flash BF16E4 head: NINFER_HY4_FLASH_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact);
    // The model holds where the head's raw rows live; loading it is the only way to that.
    const char* table_path = std::getenv("NINFER_HY4_ENGRAM");
    hy4::LoadOptions load{.artifact = artifact, .experts = ExpertResidency::Disk,
                          .engram_table = table_path ? table_path : ""};
    auto model = hy4::load_model(reader, load, device);
    const auto& source = model->bf16e4_head_source();
    if (!source.valid()) {
        std::cout << "SKIP Hy4-Flash BF16E4 head: this artifact carries no BF16E4 head source\n";
        return 77;
    }
    const cudaStream_t stream = nullptr; // the default stream: the packer and the GEMMs are serial
    const hy4::Bf16E4Head head = hy4::Bf16E4Head::pack_from_source(source, stream);
    const int rows = head.rows(), cols = head.cols();
    std::printf("head %d x %d, packed %llu bytes, raw %llu bytes, escapes %llu\n", rows, cols,
                static_cast<unsigned long long>(head.vram_bytes()),
                static_cast<unsigned long long>(head.raw_bytes()),
                static_cast<unsigned long long>(head.escape_count()));

    // 1. The weights.
    const std::vector<std::uint16_t> raw = read_raw(source);
    {
        const int tile = 4096;
        DeviceBuffer unpacked(std::size_t(tile) * cols * sizeof(__nv_bfloat16));
        std::vector<std::uint16_t> host(std::size_t(tile) * cols);
        std::uint64_t differing = 0, checked = 0;
        for (int r0 = 0; r0 < rows; r0 += tile) {
            const int rc = std::min(tile, rows - r0);
            head.unpack_rows(r0, rc, static_cast<__nv_bfloat16*>(unpacked.p), stream);
            CUDA_CHECK(cudaMemcpyAsync(host.data(), unpacked.p,
                                       std::size_t(rc) * cols * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const std::uint16_t* want = raw.data() + std::size_t(r0) * cols;
            for (std::size_t i = 0; i < std::size_t(rc) * cols; ++i) {
                differing += host[i] != want[i];
            }
            checked += std::uint64_t(rc) * cols;
        }
        std::printf("weights: %llu of %llu unpacked weights differ from the artifact\n",
                    static_cast<unsigned long long>(differing),
                    static_cast<unsigned long long>(checked));
        if (differing) {
            std::cerr << "FAIL: the packed head does not reconstruct the artifact's weights\n";
            return 1;
        }
    }

    // 2. The arithmetic, against one cuBLAS GEMM over the raw weights.
    DeviceBuffer d_raw(std::size_t(rows) * cols * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpyAsync(d_raw.p, raw.data(), std::size_t(rows) * cols * sizeof(std::uint16_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int kMaxT = 16;
    DeviceBuffer d_x(std::size_t(kMaxT) * cols * sizeof(__nv_bfloat16));
    DeviceBuffer d_ref(std::size_t(kMaxT) * rows * sizeof(__nv_bfloat16));
    DeviceBuffer d_out(std::size_t(kMaxT) * rows * sizeof(__nv_bfloat16));
    DeviceBuffer d_tile(std::size_t(std::min(rows, 16384)) * cols * sizeof(__nv_bfloat16));
    std::vector<__nv_bfloat16> x(std::size_t(kMaxT) * cols);
    for (std::size_t i = 0; i < x.size(); ++i) {
        // A deterministic, non-degenerate activation: values a real hidden state spans.
        x[i] = __float2bfloat16(float((i * 2654435761u) % 2001) / 1000.0F - 1.0F);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_x.p, x.data(), x.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
    std::vector<std::uint16_t> ref(std::size_t(kMaxT) * rows), out(std::size_t(kMaxT) * rows);
    for (int T : {1, 2, 4, 8, 9, 16}) {
        hy4::kernels::gemm_bf16_bf16(rows, T, cols, static_cast<const __nv_bfloat16*>(d_raw.p),
                                static_cast<const __nv_bfloat16*>(d_x.p),
                                static_cast<__nv_bfloat16*>(d_ref.p), stream);
        if (T <= 8) {
            head.gemv_bf16(static_cast<const __nv_bfloat16*>(d_x.p), T,
                           static_cast<__nv_bfloat16*>(d_out.p), stream);
        } else {
            // What project_bf16 does for T > 8: unpack a tile, GEMM with the full row stride.
            const int tile_rows = std::min(rows, 16384);
            for (int r0 = 0; r0 < rows; r0 += tile_rows) {
                const int rc = std::min(tile_rows, rows - r0);
                head.unpack_rows(r0, rc, static_cast<__nv_bfloat16*>(d_tile.p), stream);
                hy4::kernels::gemm_bf16_bf16(rc, T, cols, static_cast<const __nv_bfloat16*>(d_tile.p),
                                        static_cast<const __nv_bfloat16*>(d_x.p),
                                        static_cast<__nv_bfloat16*>(d_out.p) + r0, stream, rows);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(ref.data(), d_ref.p, ref.size() * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(out.data(), d_out.p, out.size() * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::uint64_t differing = 0, argmax_diff = 0;
        float worst = 0.0F;
        for (int t = 0; t < T; ++t) {
            const std::uint16_t* a = ref.data() + std::size_t(t) * rows;
            const std::uint16_t* b = out.data() + std::size_t(t) * rows;
            int ia = 0, ib = 0;
            for (int r = 0; r < rows; ++r) {
                differing += a[r] != b[r];
                const float fa = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&a[r]));
                const float fb = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b[r]));
                worst = std::max(worst, std::abs(fa - fb));
                if (fa > __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&a[ia]))) { ia = r; }
                if (fb > __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b[ib]))) { ib = r; }
            }
            argmax_diff += ia != ib;
        }
        std::printf("T=%2d %-9s vs cuBLAS on the raw weights: %llu of %llu outputs differ, "
                    "max |d| %.3g, argmax differs on %llu of %d rows\n",
                    T, T <= 8 ? "fused GEMV" : "tiled GEMM",
                    static_cast<unsigned long long>(differing),
                    static_cast<unsigned long long>(std::size_t(T) * rows), worst,
                    static_cast<unsigned long long>(argmax_diff), T);
    }
    std::cout << "the weight round trip is exact; the arithmetic differences above are the "
                 "finding, not a failure\n";
    return 0;
}
