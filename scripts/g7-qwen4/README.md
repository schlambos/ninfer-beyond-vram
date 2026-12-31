# G7 Qwen4-35B-A3B

The G7 branch preserves the original engine history above `b52c484a1`.
`ea961114ca7237b02af9a4b2c2159bc72464420c` is the optimized GSQ-RCO build.
`92e22f847625f7acb20019f9267c8259112e39a6` is the engine and converter used
for Unsloth Dynamic 3.5 IQ2_S. Later files in this directory capture the
deployment and the measurement tools.

## Live deployment

The three files `run-qwen4.sh`, `device-profiles.json` and `ninfer-qwen4.service`
are copies from `/home/matt/ninfer-lab/config/qwen4/`. The installed systemd
unit matches this copy. It runs `bin-qwen4-intel-speed/ninfer-serve` with
`models/qwen4-intel-speed/candidate-q6k-head.ninfer` (artifact ID
`0c1201c6a7654c49af7fcc864bbe773f`) and model ID `Qwen4-35B-A3B`. The launcher
uses the engine defaults for the proposal-only greedy draft path and measured
automatic schedule; target scoring stays full and no environment override is required.
It binds to `127.0.0.1` by default; set `QWEN4_BIND_HOST` to override the bind
host. The installed G7 service sets that variable in a host-local systemd
drop-in, intentionally outside Git. The profile was calibrated at `b687f484d`
and used by the incumbent and engineered builds. `run-gsq.sh` is the preserved
pre-UD launcher, separate from the service.

`deployment.sha256` identifies the installed binaries, shared configuration
and model files relative to `/home/matt/ninfer-lab/`; host-local drop-ins are
not included. The generated executables
and model weights stay outside Git. The IQ2_S file is 15,104,378,624 bytes,
artifact ID `f45fb849732d4c0ead6fff26c40b2c14`, with 1,190 objects and
15,100,999,424 payload bytes. The writer generates a fresh UUID per
conversion, so the full-file hashes identify the original files. The engineered
candidate's full-file SHA-256 is
`7876955d719529c635e7b8efbbc24b8688fe2ee88dc0bd05936447763759e997`; the
incumbent artifact and launcher remain preserved for the owner's explicit decision.

## Build and conversion

The checkout is `~/ninfer-lab/src/qwen4-g7-opt`. For a fresh build from
the repository root, the G7 used Ninja, GCC 15 and CUDA 13.4. The original
build used a shared archive cache; `cmake/MediaSources.cmake` pins all three
archive hashes and the fetch script populates the normal in-tree cache.

```bash
scripts/fetch-media-sources.sh
B=$HOME/ninfer-lab/build/qwen4-g7-opt-sm75
cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.4/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DNINFER_CUDA_PTX=OFF \
  -DNINFER_BUILD_APPS=ON -DNINFER_BUILD_BENCHMARKS=OFF -DBUILD_TESTING=ON
ninja -C "$B" ninfer ninfer-serve ninfer-perplexity
```

`inputs.sha256` records the first shard, vision projector and release
metadata relative to `~/ninfer-lab/models/qwen4-ud35/`. The conversion used
`~/ninfer-lab/venv` with Python 3.14.4, PyTorch 2.16.0+cpu, NumPy 2.5.5
and gguf 0.19.0. The proposal ranking is tracked under
`tools/freq_corpus/fixtures/ranking/`.

```bash
M=$HOME/ninfer-lab/models/qwen4-ud35
hf download Qwen/Qwen4-35B-A3B \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --include '*.json' 'tokenizer-compat/*' --local-dir "$M/qwen4-release"
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision b068eeccbecff93347583944ec4d42bca763b8ce \
  --include 'UD-IQ2_S/*-00001-of-00002.gguf' mmproj-BF16.gguf \
  --local-dir "$M/gguf"
scripts/g7-qwen4/convert.sh IQ2_S
```

`convert.sh` expects the existing v3 BF16 n-gram table in `models/qwen4/`.
Its 160,003,584 × 128 BF16 values have payload SHA-256
`e777baa9cd999d82c13ff4abefdf3ba2fe50be385ede6b959313bf99526536bd`.
For a fresh table use the BF16 table conversion in `docs/qwen4-conversion.md`
with `--artifact-version 3`. The first UD shard contains the MTP block.
The second shard contains only the table, which this deployment already
has on disk. The converter checks its binding, dimensions and hash constants
and uses the stored digest. The server still needs the table file at runtime.

## Measurement tools

`eval/` preserves the G7 requests, benchmark clients, quality and behaviour
checks, and the header and decoder checks. Run from a scratch copy of this
directory and its parent conversion script. `run.sh` starts standalone
servers on a free G7; `measure.py IQ2_S long` uses the existing service.
The WikiText input in `~/ninfer-lab/evidence/g7-qwen4-rect-20261228/ppl/`
is the first 40,960 bytes of `eval/corpora/perplexity-1m/data/wikitext/00.txt`
in the repository. `quality.py` leaves the coding answer pending human
review. `headers/reviewed.py` executes the selected answer; only use it
after reading and approving that code.

For the Q5_1 decoder comparison, `eval/headers/q5.sh` uses a 960-byte
`q5-first.gguf_file` in its working directory: bytes 0–959 of
`engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file` at the same Unsloth revision.
It contains a 192-byte header and eight rows. The comparison used the
G7 build's static libraries and gguf-py rounded to BF16.
