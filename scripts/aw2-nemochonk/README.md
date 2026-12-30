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

## Quality-first pass, 2026-12-30 (`quality/`)

The live artifact changed; the engine source did not. `nemochonk-opt/serve-stq.sh` now serves
`nemochonk-opt/stq-frontier/dense6.ninfer`, every text dense tensor and the output head
re-encoded from the Unbound source at six bits by the existing `mix.py dense6:28` recipe, with
the graft manifest it already named (`nemochonk-opt/stq-graft/manifests/t650_cf010.json`). The
flags are unchanged: host experts, one transfer bank, prefill chunk 256, 262,144 context, port
8080. `deployment.sha256` lists the new launcher and artifact.

### Results, both configurations with the graft, measured the same day

| measurement | five-bit dense (previous live) | six-bit dense (live now) |
|---|---|---|
| similarity with the clean reference, corpus | 95.81 % (37,237/38,866) | 96.68 % (37,574/38,866) |
| similarity, the reference's own answers | 96.02 % (22,506/23,438) | 96.96 % (22,724/23,437) |
| fresh-text perplexity (15,345 positions) | 5.462482 | 5.457758 |
| graft holdout perplexity (12,276 positions) | 4.511460 | 4.503187 |
| the earlier 65 questions, prefix / contains | 58 / 56 | 56 / 54 |
| 86 fresh questions, prefix / contains | 79 / 81 | 79 / 81 |
| speed, mean of medians (`bench_quick.py` 2 x 400) | 52.39 tok/s | 49.28 tok/s |
| expert cache / slots / hit rate | 1,860 MiB / 1,094 / 51.2 % | 1,368 MiB / 940 / 47.3 % |

The three items whose grading differs on the earlier 65 questions: Burundi (five bits with the
graft answers Gitega, six bits answers Bujumbura, a real regression); the SI unit of resistance
(both answer ohm, six bits phrases it past the grader's eight-word window); PyTorch softmax (six
bits answers `torch.nn.functional.softmax`, a different valid function). No item of the 86 fresh
questions changed grading.

### What limits the comparison

- Logprobs are BF16, so the margin between the first and second choice comes in steps of 1/16 nat.
  About 2.7 % of positions lie within one step and agree with the reference about half the time,
  which is roughly 1.3 points of disagreement that no weight change removes.
- Where the first choice leads by 1.0 nat or more (71.6 % of positions) agreement is 99.98 %; the
  reference's choice is the test's second choice at 85 % of the differences.
- Prefill chunk size (256 against 2048 rows), CPU expert arithmetic (every miss on the GPU) and
  the reference's own launch flags (disk experts, 65,536 context, no device profile) each left the
  count unchanged. The reference was produced on an RTX 3090 and this host is an RTX 4070 Laptop,
  which is the part of the engine-path term that cannot be changed here.
- The decode path does not always choose what the scoring path would: over two 300-token
  generations the decoder differed from the teacher-forced first choice at 6 to 13 of 299
  positions, with and without CPU expert products. The similarity figures describe the scoring
  path.

### The graft on this artifact

`quality/refit.py` re-ran the existing fifteen calibration points on the six-bit artifact by dev
NLL and selected `t650_cf010` (tau 0.650, alpha 0.244721), the manifest the STQ3 fit had selected;
the interpolated vertex at the same tau was worse. Holdout controls: off 1.504920, on 1.504785,
shuffled 1.505295. The dev trace behind the choice (`quality/results/margins_dense6.txt`)
has 453 / 1,051 / 1,337 / 1,411 / 2,167 rows above tau 0.96 / 0.80 / 0.65 / 0.50 / 0.15 against
453 / 1,047 / 1,321 / 1,408 / 2,148 in the STQ3 plan. The calibration's alpha scale is
`alpha_full x m_act = 0.58616` at every tau.

### Rebuild, refit and re-measure

```bash
cd /home/matt/nemochonk-opt/stq-frontier && ~/ninfer-lab/oqvenv-cu/bin/python -u mix.py dense6:28
cd /home/matt/nemochonk-opt/quality
python3 refit.py /home/matt/nemochonk-opt/stq-frontier/dense6.ninfer dense6
bash final.sh /home/matt/nemochonk-opt/stq-frontier/dense6.ninfer t650_cf010 256 on
bash deploy_final.sh /home/matt/nemochonk-opt/stq-frontier/dense6.ninfer
```

`fresh-inputs.sha256` identifies the fresh evaluation material, with the paths it has on the
host: the 86 questions written for this pass, committed here as `quality/fresh_questions.jsonl`
(on the host `nemochonk-opt/quality/fresh/fresh_questions.jsonl`), and ten texts from Wikipedia,
arXiv and CPython fetched by `quality/fetch_fresh.py` (`quality/SOURCES.md` names each source).
The texts stay outside Git.
