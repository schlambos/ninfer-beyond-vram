// Staging path adapted from tests/ops/test_ngram_rows.cpp::run_iq4nl.
#include "core/device_launch.h"
#include "ninfer/ops/ngram_rows.h"
#include "ops/op_tester.h"
#include <fstream>
using namespace ninfer;
using namespace ninfer::test;
int main() {
    const int heads=8, tokens=1, rows=heads*tokens, kWidth=128;
    const int row_bytes=ops::ngram_row_bytes(ops::NgramRowFormat::Q5_1,kWidth);
    std::vector<std::uint8_t> staged(rows * row_bytes);
    std::ifstream f("q5-first.gguf_file",std::ios::binary);
    if (!f.seekg(192).read(reinterpret_cast<char*>(staged.data()),staged.size())) return 1;
    GuardedDeviceBuffer d_rows(staged.size()), d_out(rows*kWidth*2);
    d_rows.copy_from_host(staged.data(), staged.size());
    Tensor t_rows(d_rows.data(), DType::U8, {row_bytes, rows});
    Tensor t_out(d_out.data(), DType::BF16, {heads * kWidth, tokens});
    ops::ngram_embed_rows(t_rows, ops::NgramRowFormat::Q5_1, heads, t_out, nullptr);
    cuda_synchronize();
    const auto values=from_device_bf16(d_out.data(),rows*kWidth);
    std::ofstream("q5.decoded",std::ios::binary).write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(double));
}
