// The vector products (and Volta's matrix product) for one block type, in their own unit so they
// build in parallel with the others.
#include "ggml_bridge_vec.cuh"

NINFER_GGUF_VECTOR_INSTANCE(GGML_TYPE_Q6_K);
NINFER_GGUF_SM70_MATRIX_INSTANCE(GGML_TYPE_Q6_K);

namespace ninfer::ops::gguf {
void set_dense_q6k_schedule(const char* spec) {
    detail::vec::q6k_schedule_storage() = detail::vec::parse_q6k_schedule(spec);
}
} // namespace ninfer::ops::gguf
