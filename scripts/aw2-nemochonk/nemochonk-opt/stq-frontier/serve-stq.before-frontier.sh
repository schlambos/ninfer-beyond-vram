#!/bin/bash
# Mistral 5 Nano Unbound, OrbitQuant STQ 3-bit: upstream's 3-bit file with Unbound's edited tensors
# re-encoded (models/stq/make_unbound_stq3.py). Engine: upstream ninfer-all master 411d171a0, sm_89.
# Restart with: bash ~/nemochonk-opt/serve-stq.sh [extra flags]
# 2.5-bit instead: STQ_MODEL=/home/matt/ninfer-lab/models/stq/Mistral-5-Nano-95B-A7B-Unbound-OrbitQuant-STQ-2.5bit-ninferall-v4.ninfer bash ~/nemochonk-opt/serve-stq.sh
BIN=/home/matt/ninfer-lab/build/ninfer-stq-graft-sm89/apps/ninfer-serve
M=${STQ_MODEL:-/home/matt/ninfer-lab/models/stq3/Mistral-5-Nano-95B-A7B-Unbound-OrbitQuant-STQ-3bit-ninferall-v4.ninfer}
O=/home/matt/nemochonk-opt
export LD_LIBRARY_PATH=/usr/local/cuda-13.4/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
if ss -ltn 2>/dev/null | grep -q ":8080 "; then echo "serve-stq: port 8080 is already in use; refusing to start" >&2; exit 1; fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q "[0-9]"; then echo "serve-stq: GPU already has compute apps; refusing to start" >&2; exit 1; fi
nohup "$BIN" "$M" --model-id Mistral-5-Nano-95B-A7B-Unbound --max-concurrency 1 \
  --host 0.0.0.0 --port 8080 \
  --expert-residency host \
  --engram-graft /home/matt/nemochonk-opt/stq-graft/manifests/t650_cf010.json \
  --structured-output \
  --spec none --prefill-chunk 256 \
  --max-context 262144 --device-profile-path /home/matt/nemochonk-opt/devprof-stq.json "$@" > "$O/serve-stq.log" 2>&1 < /dev/null &
echo "started pid $!"
