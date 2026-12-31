#!/bin/bash
# Run the existing G7 quality and behaviour clients against one standalone artifact.
# Usage: run_practical.sh ARTIFACT BINARY OUTDIR [Q6K_PROXY=1]
# The coding answer remains pending explicit review in headers/reviewed.py.
set -euo pipefail
ARTIFACT=$1
BINARY=$2
OUTDIR=$3
PROXY=${4:-1}
LAB=/home/matt/ninfer-lab
ROOT=$LAB/src/qwen4-g7-opt
PY=$LAB/venv/bin/python
TABLE=$LAB/models/qwen4/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer
PROFILE=$LAB/config/qwen4/device-profiles.json
mkdir -p "$(dirname "$OUTDIR")"
mkdir "$OUTDIR"
if pgrep -x ninfer-serve; then
  printf '%s\n' 'another ninfer-serve is running' >&2
  exit 1
fi
while IFS= read -r name; do unset "$name"; done < <(compgen -e NINFER_ || true)
export NINFER_Q6K_PROXY=$PROXY
export NINFER_DEVICE_PROFILES=$PROFILE
cd "$ROOT"
printf '%s\n' "artifact=$ARTIFACT" "binary=$BINARY" "proxy=$PROXY" "host=127.0.0.1" "port=8080" "max_context=262144" "drafts=7" "kv=int8" "experts=host" "embedding=host" > "$OUTDIR/command.txt"
"$BINARY" "$ARTIFACT" \
  --ngram-table "$TABLE" --ngram-residency disk \
  --model-id Qwen4-35B-A3B --host 127.0.0.1 --port 8080 \
  --max-context 262144 --max-concurrency 1 --kv-dtype int8 \
  --expert-residency host --embedding-residency host --expert-cache-mib auto \
  --spec mtp --draft-tokens 7 --draft-min-p 0.8 --lookup-ngram 8 --lookup-draft-tokens 7 \
  --structured-output --device-profile auto --device-profile-path "$PROFILE" \
  > "$OUTDIR/server.log" 2>&1 &
pid=$!
cleanup() {
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid"
    for _ in {1..120}; do
      if ! kill -0 "$pid" 2>/dev/null; then break; fi
      sleep 0.25
    done
    if kill -0 "$pid" 2>/dev/null; then kill -9 "$pid"; fi
    wait "$pid" || true
  fi
}
trap cleanup EXIT
ready=0
for _ in {1..480}; do
  if ! kill -0 "$pid" 2>/dev/null; then
    tail -30 "$OUTDIR/server.log" >&2
    exit 1
  fi
  if "$PY" -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2).read()' 2>/dev/null; then
    ready=1
    break
  fi
  sleep 0.25
done
if [ "$ready" != 1 ]; then
  tail -30 "$OUTDIR/server.log" >&2
  exit 1
fi
"$PY" -c 'import json,urllib.request; print(json.dumps(json.load(urllib.request.urlopen("http://127.0.0.1:8080/v1/models")),indent=2))' > "$OUTDIR/models.json"
"$PY" -c 'import json,urllib.request; print(json.dumps(json.load(urllib.request.urlopen("http://127.0.0.1:8080/stats")),indent=2))' > "$OUTDIR/stats-start.json"
"$PY" scripts/g7-qwen4/eval/quality.py http://127.0.0.1:8080 "$OUTDIR/quality.json" | tee "$OUTDIR/quality.out"
"$PY" scripts/g7-qwen4/eval/behaviour.py "$OUTDIR/behaviour.json" | tee "$OUTDIR/behaviour.out"
"$PY" -c 'import json,urllib.request; print(json.dumps(json.load(urllib.request.urlopen("http://127.0.0.1:8080/stats")),indent=2))' > "$OUTDIR/stats-end.json"
if [ "${SKIP_HASH:-0}" = 1 ]; then
  printf '%s\n' 'large artifact/binary hashes skipped; see integrated-build-sha256.txt and the candidate run manifest' > "$OUTDIR/HASH_MODE"
  sha256sum "$OUTDIR/quality.json" "$OUTDIR/behaviour.json" "$OUTDIR/server.log" > "$OUTDIR/SHA256SUMS"
else
  sha256sum "$ARTIFACT" "$BINARY" "$OUTDIR/quality.json" "$OUTDIR/behaviour.json" "$OUTDIR/server.log" > "$OUTDIR/SHA256SUMS"
fi
git rev-parse HEAD > "$OUTDIR/source-head.txt"
git status --short > "$OUTDIR/source-status.txt"
cleanup
trap - EXIT
printf '%s\n' 'Review the coding answer before running headers/reviewed.py.'
