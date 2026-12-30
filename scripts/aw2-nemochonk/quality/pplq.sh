#!/bin/bash
# pplq.sh TAG CORPUS ARTIFACT [MANIFEST]: disjoint NLL of ARTIFACT on dev, ho or fresh, with the
# graft calibration's settings (1024 context, FP8 KV, host experts, the STQ device profile).
T=$1; C=$2; MOD=$3; M=$4
Q=/home/matt/nemochonk-opt/quality
B=/home/matt/ninfer-lab/build/ninfer-stq-graft-sm89/apps/ninfer-perplexity
case $C in
  dev) CM=/home/matt/nemochonk-opt/unbound-calib-20261228/corpus_dev/manifest.json;;
  ho) CM=/home/matt/nemochonk-opt/unbound-calib-20261228/corpus_heldout/manifest_12.json;;
  fresh) CM=$Q/fresh/manifest.json;;
  *) echo "unknown corpus $C" >&2; exit 2;;
esac
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/targets/x86_64-linux/lib HOME=$Q/home
G=""; [ -n "$M" ] && G="--engram-graft $Q/manifests/$M.json"
mkdir -p $Q/runs
$B $MOD --corpus $CM --context 1024 --disjoint --kv-dtype fp8 --expert-residency host $G \
  --output $Q/runs/${C}_$T > $Q/runs/${C}_$T.log 2>&1
echo "$C $T exit $? $(grep -E "^overall" $Q/runs/${C}_$T.log)"
