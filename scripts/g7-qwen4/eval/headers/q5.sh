set -eu
L=$HOME/ninfer-lab
B=$L/build/qwen4-g7-opt-sm75
S=$L/src/qwen4-g7-opt
py=$L/venv/bin/python
defs=$(grep -m1 -A3 "ngram_rows.cu.o:" "$B/build.ninja" | sed -n 's/^  DEFINES = //p')
g++ -std=c++20 $defs -I$S/src -I$S/include -I$S/tests -I/usr/local/cuda/include q5.cpp \
    -Wl,--start-group $B/src/ops/lib*.a $B/src/core/lib*.a -Wl,--end-group \
    -L/usr/local/cuda/lib64 -lcudart -lcublas -lcublasLt -lcuda -o q5
./q5
"$py" - <<'PY'
import gguf, numpy as np, torch
data=np.fromfile("q5-first.gguf_file",dtype=np.uint8,offset=192).reshape(8,96)
expected=torch.from_numpy(gguf.dequantize(data,gguf.GGMLQuantizationType.Q5_1)).bfloat16().float().numpy()
out=np.fromfile("q5.decoded",dtype=np.float64).reshape(expected.shape)
print("Unsloth Q5_1 table sample, identical to gguf-py after BF16 rounding:",np.sum(out==expected),"/",expected.size)
PY
