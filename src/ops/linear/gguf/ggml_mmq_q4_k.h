#pragma once

#include <cuda_runtime.h>

namespace ninfer::ops::gguf {

// A call of the ordinary Q4_K matrix route with no stream-K reduction and full
// tiles. The caller also establishes uniform weight headers for every block,
// contiguous aligned GGUF rows, a unit multiplier and no column permutation.
[[nodiscard]] bool uniform_q4k_fits(int rows, int k, int columns);
void uniform_q4k_matrix(const void* weight, int rows, int k, const void* activation,
                        int columns, float* out, int stride, cudaStream_t stream);

} // namespace ninfer::ops::gguf
