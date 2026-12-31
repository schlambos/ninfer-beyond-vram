#include <execinfo.h>
// The launch helpers a kernel needs from the device layer, in a unit of their own: a module that
// carries kernels outside the runtime (the Windows kernel DLL) links its own copy of them without
// the rest of device.cu. Each copy calls its own module's CUDA runtime, which registered that
// module's kernels.
#include "core/device_launch.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>

namespace ninfer {

void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err == cudaSuccess) { return; }
    std::fprintf(stderr, "%s:%d: CUDA_CHECK(%s) failed: %s: %s\n", file, line, expr,
                 cudaGetErrorName(err), cudaGetErrorString(err));
    std::abort();
}

void raise_dynamic_shared_memory(const void* kernel, int bytes) {
    static std::mutex mutex;
    static std::map<std::pair<int, const void*>, int> raised;
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    const std::scoped_lock lock(mutex);
    int& limit = raised[{device, kernel}];
    if (limit >= bytes) { return; }
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (bytes > optin) {
        std::fprintf(stderr, "[smem] kernel %p wants %d bytes; device opt-in max %d\n",
                     kernel, bytes, optin);
        void* frames[32];
        const int depth = backtrace(frames, 32);
        backtrace_symbols_fd(frames, depth, 2);
    }
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    limit = bytes;
}

} // namespace ninfer
