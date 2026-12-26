#!/bin/bash
set -u
G=/home/matt/ninfer-lab/glimmer-run
E=/home/matt/ninfer-lab/evidence/glimmer-20261225/final
cd $G
export NINFER_DEVICE_PROFILES=$G/device-profiles.json
/home/matt/ninfer-lab/build/glimmer-base/apps/ninfer-serve --config $G/glimmer-aw1.ini --host 127.0.0.1 --port 8080 \
  --max-context 131072 --host-layers-from 6 --chat-template $G/template-pinned.jinja > $E/serve-retrieval.log 2>&1 &
SPID=$!
trap "kill $SPID 2>/dev/null" EXIT
for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8080/v1/models > /dev/null && break; sleep 2; done
python3 $G/retrieval.py http://127.0.0.1:8080 $E/retrieval.json 131072
kill $SPID; wait $SPID 2>/dev/null
echo RUN_RETRIEVAL_DONE
