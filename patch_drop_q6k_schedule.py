"""One-off patch: drop the G7-only staged Q6_K schedule from the Agnes branch.

The G7 Qwen4 branch's src/ops/linear/gguf/ggml_bridge_vec.cuh carried a staged dense Q6_K
vector schedule (NINFER_Q6K_VEC, commit 916b246b7). The Agnes branch takes upstream's
ggml_bridge_vec.cuh, which has no such schedule, and nothing in the Agnes build reads it:
the branch serves STQ weights and the GGUF Q6_K head path of exp/qwen4-g7-opt is not part
of it. The declaration and its definition go together.
"""
from pathlib import Path

vec = Path("src/ops/linear/gguf/ggml_vec_q6_k.cu")
s = vec.read_text()
old = """
namespace ninfer::ops::gguf {
void set_dense_q6k_schedule(const char* spec) {
    detail::vec::q6k_schedule_storage() = detail::vec::parse_q6k_schedule(spec);
}
} // namespace ninfer::ops::gguf
"""
assert s.count(old) == 1, "definition"
vec.write_text(s.replace(old, ""))

header = Path("src/ops/linear/gguf/ggml_bridge.h")
t = header.read_text()
lines = t.splitlines(keepends=True)
out, skipping = [], False
for line in lines:
    if line.startswith("// The dense Q6_K vector schedule (NINFER_Q6K_VEC"):
        skipping = True
    if skipping:
        if line.strip() == "void set_dense_q6k_schedule(const char* spec);":
            skipping = False
        continue
    out.append(line)
header.write_text("".join(out))
print("removed the staged Q6_K schedule declaration and definition")
