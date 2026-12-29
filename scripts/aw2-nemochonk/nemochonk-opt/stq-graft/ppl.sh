# ppl.sh TAG CORPUS(dev|ho) [manifest] [extra env]
T=$1; C=$2; M=$3
D=/home/matt/nemochonk-opt/stq-graft
B=/home/matt/ninfer-lab/build/ninfer-stq-graft-sm89/apps/ninfer-perplexity
MOD=${STQ_MODEL:-/home/matt/ninfer-lab/models/stq3/Mistral-5-Nano-95B-A7B-Unbound-OrbitQuant-STQ-3bit-ninferall-v4.ninfer}
[ $C = dev ] && CM=/home/matt/nemochonk-opt/unbound-calib-20261228/corpus_dev/manifest.json || CM=/home/matt/nemochonk-opt/unbound-calib-20261228/corpus_heldout/manifest_12.json
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/targets/x86_64-linux/lib HOME=$D/home
G=""; [ -n "$M" ] && G="--engram-graft $D/manifests/$M.json"
$B $MOD --corpus $CM --context 1024 --disjoint --kv-dtype fp8 --expert-residency host $G --output $D/runs/${C}_$T > $D/runs/${C}_$T.log 2>&1
echo "$C $T exit $? $(grep -E "^overall" $D/runs/${C}_$T.log)"
