# serve-graft-test.sh MANIFEST|none LOG [extra flags]: loopback STQ server from the graft build
M=$1; LOG=$2; shift 2
B=/home/matt/ninfer-lab/build/ninfer-stq-graft-sm89/apps/ninfer-serve
MOD=${STQ_MODEL:-/home/matt/ninfer-lab/models/stq3/Mistral-5-Nano-95B-A7B-Unbound-OrbitQuant-STQ-3bit-ninferall-v4.ninfer}
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/targets/x86_64-linux/lib
G=""; [ "$M" != none ] && G="--engram-graft /home/matt/nemochonk-opt/stq-graft/manifests/$M.json"
nohup $B $MOD --model-id Mistral-5-Nano-95B-A7B-Unbound --max-concurrency 1 --host 127.0.0.1 --port 8080 --expert-residency host --structured-output --spec none --prefill-chunk 256 --max-context 262144 --device-profile-path /home/matt/nemochonk-opt/devprof-stq.json $G "$@" > $LOG 2>&1 < /dev/null &
for i in $(seq 400); do curl -sf localhost:8080/health >/dev/null && exit 0; kill -0 $! 2>/dev/null || { tail -3 $LOG; exit 1; }; sleep 1; done; exit 1
