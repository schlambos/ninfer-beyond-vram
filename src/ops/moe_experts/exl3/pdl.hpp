#pragma once
#include <cuda_runtime.h>
namespace ninfer::ops::exl3_kernels {
__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_launch_dependents() {}
struct PdlScope { explicit PdlScope(bool) {} };
template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args... args) {
    kernel<<<grid, block, smem, stream>>>(args...);
}
}
