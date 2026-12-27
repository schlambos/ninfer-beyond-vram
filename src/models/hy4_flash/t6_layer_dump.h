#pragma once

// T6 integration: an env-gated per-layer dump, used to localize the first layer and position at
// which two runs of the same history differ (tools/hy4_t6/first_divergence.py reads the files).
//
// NINFER_HY4_LAYER_DUMP=DIR writes <tag>.<layer>.bin per call: a 20-byte header (u32 "T6L\0",
// layer, rows, cols, kind; kind 0 float32, 1 int32) and the data row-major. Nothing is copied
// when the variable is unset, and nothing inside a captured graph: the dump needs eager
// execution, so a run that dumps must not replay graphs.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ninfer::models::hy4_flash::t6 {

inline const char* dump_dir() {
    static const char* d = std::getenv("NINFER_HY4_LAYER_DUMP");
    return (d && *d) ? d : nullptr;
}

inline bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) != cudaSuccess ||
           status != cudaStreamCaptureStatusNone;
}

inline void dump(const char* tag, std::uint32_t layer, const void* device, std::uint32_t rows,
                 std::uint32_t cols, std::uint32_t kind, cudaStream_t stream) {
    const char* dir = dump_dir();
    if (dir == nullptr || device == nullptr || capturing(stream)) { return; }
    const std::size_t elem = kind == 0 ? sizeof(float) : sizeof(std::int32_t);
    std::vector<unsigned char> host(std::size_t(rows) * cols * elem);
    if (cudaMemcpyAsync(host.data(), device, host.size(), cudaMemcpyDeviceToHost, stream) !=
        cudaSuccess) {
        return;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { return; }
    char path[512];
    std::snprintf(path, sizeof path, "%s/%s.%u.bin", dir, tag, layer);
    if (std::FILE* f = std::fopen(path, "wb")) {
        const std::uint32_t head[5] = {0x004C3654u, layer, rows, cols, kind};
        std::fwrite(head, sizeof head, 1, f);
        std::fwrite(host.data(), 1, host.size(), f);
        std::fclose(f);
    }
}

} // namespace ninfer::models::hy4_flash::t6
