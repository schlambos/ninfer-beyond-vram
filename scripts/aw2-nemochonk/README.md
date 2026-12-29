# AW2 NemoChonk Nano Unbound

The deployed engine source is `f5d666600d6f18aabdf197b45257f1e5aaa08942`
on `aw2-stq-graft`. `1b7470b71` ports Engram onto `411d171a0`. The next
commit adds mixed expert dispatch, single-bank delivery selection, single-token
STQ routing and joined STQ6 dense decode. The running binary was built before
these commits and identifies itself as `2026-12-28.8-4-g411d171a0-dirty`.
Its SHA-256 identifies that build; a rebuild embeds different Git metadata.

`nemochonk-opt/serve-stq.sh` is the installed launcher. Its `exactbanks_g`
configuration uses original Unbound BF16 embeddings, all 28 MXFP4 routed
expert layers, STQ5 dense projections and head, and the STQ-calibrated
`t650_cf010.json` graft (tau 0.65, alpha 0.244721, stream 2, window 16).
`NINFER_NANO_ONE_BANK=1` selects one transfer bank. The server binds
`0.0.0.0:8080` as `Mistral-5-Nano-95B-A7B-Unbound`, with context 262144,
prefill chunk 256, host experts and speculation off.

## Files and checksums

The three subdirectories mirror paths relative to `/home/matt`. Run
`sha256sum -c "$P/deployment.sha256"` from that home directory to check
the original executables, launcher, profile, selected manifest, donor
configuration, donor assets and `exactbanks.ninfer`. `inputs.sha256`
identifies the conversion inputs. `conversions.sha256` identifies the
other converted files. Weights, tokenizers, adapter binaries, built
executables and evaluation text stay external.

The live artifact is 54,562,179,840 bytes, ID `a019aff9e76347b69ed1bc113b8009c0`.
`tools/artifact/writer.py` generates a fresh UUID on each repack. To compare
the 1,435 ordered object digests across repacks, see the command below.

## Reproduce on a fresh AW2 installation

Use a separate, idle installation with the same absolute home path. These
commands populate the deployment paths. Run them in Bash, starting in the
root of this branch at `/home/matt/ninfer-lab/src/ninfer-stq-graft`.
The build uses GCC/G++ 13, CUDA 13.4, CMake and Ninja. The media download
directory is just a cache for the three archives pinned in this checkout.

```bash
P="$PWD/scripts/aw2-nemochonk"
L="$HOME/ninfer-lab"
O="$HOME/nemochonk-opt"
D="$HOME/engram-donor"
cp -a "$P"/{ninfer-lab,nemochonk-opt,engram-donor} "$HOME/"
mkdir -p "$L/models/stq3" "$D/ds41-l1" "$D/nxtlvl-v3"
source "$L/config/env.sh"
cmake -DNINFER_MEDIA_SOURCES_DIR="$L/src/ninfer-all/third_party/media-sources" \
  -P cmake/FetchMediaSources.cmake
bash -e "$L/src/build-stq-graft.sh"
```

Use the HF CLI to obtain the original files under their respective licenses.
The MXFP4 file is the NInfer v4 conversion of nokeepai's Unbound checkpoint.
The local donor configuration expands DeepSeek's special tokens for NInfer;
keep the two JSON config files in `ds41-l1-ninfer` from this directory.

```bash
hf download schlambo/Mistral-5-Nano-95B-A7B-Unbound-NInfer \
  Mistral-5-Nano-95B-A7B-Unbound-MXFP4-ninferall-v4.ninfer \
  --revision 668870b1e4d905e92f6a6e88c312cbbb236cb768 --local-dir "$L/models"
hf download WaveCut/NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-3bit-NInfer-all \
  NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-3bit-ninferall-v4.ninfer \
  --revision 7940f14a4d4be406199d09a9ae41ec6114a4e135 --local-dir "$L/models/stq3"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model-00047-of-00048.safetensors tokenizer.json \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --local-dir "$D/ds41-l1"
ln -s "$D/ds41-l1/tokenizer.json" "$D/ds41-l1-ninfer/tokenizer.json"
hf download nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3 \
  --include 'basalt_pr3932/*' --revision 7cbec9ba54ddc54c12af7ac3a37396f0bf348a85 \
  --local-dir "$D/nxtlvl-v3"
```

### Convert and launch

The converter used Python 3.14.4 and the CUDA build of PyTorch. The packaged
`patchlib` imports conversion tools from this branch; the original separate
`ninfer-stq` checkout had the same tools at `411d171a0`.

```bash
python3.14 -m venv "$L/oqvenv-cu"
PY="$L/oqvenv-cu/bin/python"
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130
"$PY" -m pip install orbitquant==0.25.1 numpy==2.5.5 safetensors==0.8.0
cd "$L/models/stq"
"$PY" -u make_unbound_stq3.py
cd "$O/stq-frontier"
"$PY" -u mix.py exactbanks:28
```

`unbound_changes.json` lists the edited expert rows and matrices relative to
Preview. The first step copies the 3-bit Preview file, replaces edited weights
from Unbound using the original widths and rotations, and updates v4 digests.
It retains the source artifact ID used by `dev-counts.json`. `mix.py` ranks
layers by routing-weighted OrbitQuant error per extra byte and replaces the
embeddings and both expert matrices of every selected layer. It checks the
copied objects against their source digests. The saved counts and graft
manifest let this conversion run without the calibration corpora.

From the checkout, read the SHA-256 of the v4 object digest table (expected
`883a31792f67b67295d08503b5445809464e29628e74982a008cdbfdf87beccc`):

```bash
cd "$L/src/ninfer-stq-graft"
"$PY" - <<'PY'
import hashlib
from pathlib import Path
from tools.artifact.reader import Artifact
a = Artifact.open(Path.home() / "nemochonk-opt/stq-frontier/exactbanks.ninfer")
print(hashlib.sha256(a.hashes[64:]).hexdigest())
PY
bash "$O/serve-stq.sh"
```

## Calibration and other frontier points

`aw2-calibration.json` contains the disjoint NLL results from the original
reports. `stq-graft/wave1_plan.json` preserves the gate-margin strengths and
active counts. `selection.json` records the development choice. The 15
grid points, interpolated vertex and shuffled controls are in `manifests/`.
The chosen STQ graft was reused for the hybrid without refitting.

For optional offline replay, supply the text files identified by
`calibration-inputs.sha256` under the listed home-relative paths. The
calibration uses the two committed corpus manifests. The eval and
similarity scripts additionally use the external eval set, answer texts
and clean reference outputs. Run these steps with the GPU and port free.
The packaged profiling and calibration helpers omit the original session's
process management and automatic launcher replacement.

```bash
cd "$O/stq-graft"
mkdir -p runs home/.cache/ninfer
cp ../devprof-stq.json home/.cache/ninfer/device-profiles.json
NINFER_ENGRAM_TRACE="$PWD/runs/trace_true.txt" \
  NINFER_ENGRAM_TRACE_H="$PWD/runs/trace_true_h.bin" bash ppl.sh trace dev trace_true
for split in dev ho; do
  bash ppl.sh base "$split"
  bash ppl.sh unbound "$split" unbound_cal
  bash ppl.sh unbound_shuf "$split" unbound_cal_shuf
done
bash wave1.sh
python3 finish-graft.py
cd "$O/stq-frontier"
# Optional: replace the captured route counts using the dev streams.
python3 frontier.py profile
"$PY" -u mix.py embed:0 half:14 dense6:28
python3 batch.py embed:0:1:0 half:14:1:1 exactbanks:28:1:1 dense6:28:1:1 dense6:28:0:1
python3 select_live.py ho exactbanks_g
```

Each `batch.py` argument is `tag:MXFP4-layer-count:graft:one-bank`.
`aw2-frontier.json` contains the five measurements, with mixed-corpus
agreement and NLL first, then own-answer results. The selected point reached
95.93% / 96.12%, 58/65 and 54.72 tok/s. Both STQ6 runs used prefill chunk
128. The active launcher is already generated. `select_live.py live` was
the one-time transition from `stq-frontier/serve-stq.before-frontier.sh`.
Earlier `serve-stq.sh.*` snapshots refer to the pre-graft build.

The optional 2.5-bit baseline uses `make_unbound_stq.py` from `$L/models/stq`
with the Preview file in `inputs.sha256` from
`WaveCut/NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-2.5bit-NInfer-all`
revision `d9b50f5b650d0769bb54fad9eadba0c5419bdd24`. It is independent
of the live conversion.
