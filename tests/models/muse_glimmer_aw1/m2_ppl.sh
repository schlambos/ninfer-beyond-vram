#!/bin/bash
# M2 perplexity: wikitext-40k, ctx 4096 / stride 2048 (9,167 scored tokens), exact NLL per config.
set -o pipefail
E=/home/matt/ninfer-lab/evidence/glimmer-m2-20261226T1440Z/ppl
mkdir -p $E
export NINFER_DEVICE_PROFILES=/home/matt/ninfer-lab/glimmer-run/device-profiles.json
M=/home/matt/ninfer-lab/models/glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-aw1.ninfer
T=/home/matt/ninfer-lab/evidence/20261223T102533Z/infer/wikitext-40k.txt
M2=/home/matt/ninfer-lab/build/glimmer-m2/apps/ninfer-perplexity
M1=/home/matt/ninfer-lab/evidence/glimmer-m2-20261226T1440Z/m1-clean-bin/ninfer-perplexity
fail=0
run() { # name bin envs... -- args...
  local name=$1 bin=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local s=$(date +%s)
  { echo "bin=$bin sha=$(sha256sum $bin | cut -c1-16) env=${envs[*]} args=$*"; env "${envs[@]}" timeout 5400 $bin $M --text $T --context 4096 --stride 2048 --embedding-residency host --output $E/$name "$@"; echo "exit=$?"; } > $E/$name.log 2>&1
  grep -q "^exit=0" $E/$name.log || fail=1
  echo "$name $(( $(date +%s)-s ))s $(grep -oE "prompt chunks of [0-9]+" $E/$name.log | head -1) | $(grep -E "^overall" $E/$name.log) | $(grep -E "exit=" $E/$name.log)"
}
case "${1:-all}" in
all)
run m1-hl6-stream $M1 NINFER_STREAM_ROWS=256 -- --host-layers-from 6
run m1-hl6-cpu $M1 NINFER_STREAM_ROWS=0 -- --host-layers-from 6
run m2-hl6-c1024 $M2 X=1 -- --host-layers-from 6 --prefill-chunk 1024
run m2-aa-c1024 $M2 X=1 -- --host-layers-from 0 --tensor-residency "attn_=device" --prefill-chunk 1024 ;;
c512)
run m2-aa-c512 $M2 X=1 -- --host-layers-from 0 --tensor-residency "attn_=device" --prefill-chunk 512
run m2-hl6-c512 $M2 X=1 -- --host-layers-from 6 --prefill-chunk 512
run m2-hl14-c512 $M2 X=1 -- --host-layers-from 14 --prefill-chunk 512 ;;
esac
[ $fail = 0 ] && echo PPL_OK || echo PPL_FAILED
