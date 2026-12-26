#!/bin/bash
# AW1 Glimmer M3 full-vocabulary KL diagnostic on disjoint fixed histories. The reference is the
# diagnostic-only build at the deployed M2 commit, verified against the deployed M2 token IDs.
set -o pipefail
cd "$(dirname "$0")"
E=$(cat /home/matt/ninfer-lab/evidence/LATEST-GLIMMER-M3.txt)/kld-$(date -u +%H%M%S)
mkdir -p $E
G=/home/matt/ninfer-lab/models/glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-aw1.ninfer
REF=$(cat /home/matt/ninfer-lab/evidence/LATEST-GLIMMER-M3.txt)/m2-kld/ninfer-perplexity
CAND=/home/matt/ninfer-lab/build/glimmer-m3/apps/ninfer-perplexity
export NINFER_DEVICE_PROFILES=/home/matt/ninfer-lab/glimmer-run/device-profiles.json
fail=0
for category in code math prose multilingual-tool; do
  input=/home/matt/ninfer-lab/src/glimmer-aw1-m3/tests/models/muse_glimmer_aw1/kld-$category.txt
  for side in reference candidate; do
    if [ $side = reference ]; then bin=$REF; else bin=$CAND; fi
    dump=$E/$category-$side.bin
    report=$E/$category-$side-report
    echo "$(date +%T) $category $side"
    NINFER_KLD_DUMP=$dump NINFER_KLD_MAX_ROWS=24 timeout 1800 "$bin" "$G" \
      --text "$input" --context 4096 --stride 2048 --prefill-chunk 512 \
      --embedding-residency host --host-layers-from 0 --tensor-residency "attn_=device" \
      --output "$report" > $E/$category-$side.log 2>&1
    rc=$?
    echo "exit=$rc" >> $E/$category-$side.log
    [ $rc = 0 ] || { echo "FAILED $category $side"; fail=1; }
  done
  python3 /home/matt/ninfer-lab/src/glimmer-aw1-m3/tests/models/muse_glimmer_aw1/kld_compare.py \
    $E/$category-reference.bin $E/$category-candidate.bin $E/$category.json > $E/$category.summary.json || fail=1
  python3 -c 'import json,sys; s=json.load(open(sys.argv[1]))["summary"]; print(sys.argv[2], {k:s[k] for k in ("rows","kl_mean","kl_p99","kl_max","top1_agreement","exact_source_logit_rows","max_source_logit_delta")})' \
    $E/$category.json $category
done
[ $fail = 0 ] && echo M3_KLD_OK || echo M3_KLD_FAILED
exit $fail
