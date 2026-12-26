#!/bin/bash
# Start a private loopback ninfer-serve on port ${PORT:-8090}; waits until /v1/models answers.
# Usage: serve_private.sh LOG [extra args]. Prints the PID.
BIN=${BIN:-/home/matt/ninfer-lab/build/glimmer-m2/apps/ninfer-serve}
CFG=${CFG:-/home/matt/ninfer-lab/src/glimmer-aw1-m2/tests/models/muse_glimmer_aw1/glimmer-aw1-m2.ini}
LOG=$1; shift
export NINFER_DEVICE_PROFILES=/home/matt/ninfer-lab/glimmer-run/device-profiles.json
setsid $BIN --config $CFG --host 127.0.0.1 --port ${PORT:-8090} --max-context 131072 "$@" > $LOG 2>&1 < /dev/null &
pid=$!
for i in $(seq 1 150); do
  curl -sf -m 2 http://127.0.0.1:${PORT:-8090}/v1/models > /dev/null && { echo $pid; exit 0; }
  kill -0 $pid 2>/dev/null || { echo "SERVER DIED" >&2; tail -3 $LOG >&2; exit 1; }
  sleep 2
done
echo "SERVER TIMEOUT"; exit 1
