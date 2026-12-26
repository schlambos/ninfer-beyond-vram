#!/bin/bash
# AW1 Glimmer M3 perplexity control: identical corpus, windowing, chunk and placement for the
# authoritative M2 scorer and the M3 candidate. Output directories are new for every invocation.
set -o pipefail
cd "$(dirname "$0")"
E=$(cat /home/matt/ninfer-lab/evidence/LATEST-GLIMMER-M3.txt)/ppl
mkdir -p $E
G=/home/matt/ninfer-lab/models/glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-aw1.ninfer
T=/home/matt/ninfer-lab/evidence/20261223T102533Z/infer/wikitext-40k.txt
export NINFER_DEVICE_PROFILES=/home/matt/ninfer-lab/glimmer-run/device-profiles.json
fail=0
run() {
  local name=$1 bin=$2; shift 2
  local out=$E/$name
  if [ -e "$out" ]; then echo "REFUSING EXISTING $out"; fail=1; return; fi
  echo "$(date +%T) $name [${bin##*/ninfer-lab/}]"
  { echo "bin=$bin sha=$(sha256sum $bin | cut -c1-16) args=$*";
    timeout 5400 "$bin" "$G" --text "$T" --context 4096 --stride 2048 \
      --embedding-residency host --prefill-chunk 512 --host-layers-from 0 \
      --tensor-residency "attn_=device" --output "$out" "$@"; echo "exit=$?"; } > $E/$name.log 2>&1
  grep -q '^exit=0' $E/$name.log || fail=1
  grep -E '"mean_nll"|"perplexity"|"scored_tokens"|"total_nll"|exit=' $E/$name.log | tail -8
}
run m2-authoritative-c512 /home/matt/ninfer-lab/bin-glimmer-m2/ninfer-perplexity
run m3-c512 /home/matt/ninfer-lab/build/glimmer-m3/apps/ninfer-perplexity
[ $fail = 0 ] && echo M3_PPL_OK || echo M3_PPL_FAILED
exit $fail
