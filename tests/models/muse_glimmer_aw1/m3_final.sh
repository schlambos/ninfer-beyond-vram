#!/bin/bash
# AW1 Glimmer M3 final validation of one candidate binary: private loopback server (port 8090) with
# the M3 launch config -> 14-case replay (the unchanged client and requests) -> functional checks ->
# retrieval ladder 2K..near-127K -> short prompt after. Telemetry throughout. Any failed stage
# fails the run and the exit status is nonzero.
set -u -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
E=${E:-$(cat /home/matt/ninfer-lab/evidence/LATEST-GLIMMER-M3.txt)/final}
mkdir -p $E
G=/home/matt/ninfer-lab/glimmer-run
export BIN=${BIN:?candidate ninfer-serve} PORT=8090
export CFG=${CFG:-$D/glimmer-aw1-m3.ini}
sha256sum $BIN > $E/candidate-sha256.txt
sha256sum /home/matt/ninfer-lab/glimmer-run/reference-requests/*-request.json > $E/request-sha256.txt
cp $D/glimmer-aw1-m3.ini $E/
$D/telemetry.sh $E/telemetry.csv & TEL=$!
fail=0
pid=$($D/serve_private.sh $E/serve.log --chat-template $G/template-pinned.jinja) || { echo "SERVER FAILED"; kill $TEL; exit 1; }
trap "kill $TEL $pid 2>/dev/null" EXIT
grep -E "muse placement|capacity|Muse Glimmer|host rows" $E/serve.log | cut -c1-300
curl -s http://127.0.0.1:$PORT/health > $E/health.json; curl -s http://127.0.0.1:$PORT/v1/models > $E/models.json
sed -e 's#^OLD = .*#OLD = "/home/matt/ninfer-lab/glimmer-run/reference-requests"#' \
    -e 's#        body = json.load(fh)#        body = json.load(fh); body["model"] = "muse-glimmer-1.5"#' \
    /home/matt/ninfer-lab/evidence/deep-cuda-sprint-20261223T232119Z/src/replay_local.py > $E/replay_local.py
python3 $E/replay_local.py http://127.0.0.1:$PORT $E/replay > $E/replay.log 2>&1 || { echo "REPLAY FAILED"; fail=1; }
tail -20 $E/replay.log
python3 $D/m2_validate.py http://127.0.0.1:$PORT $E/validate.json > $E/validate.log 2>&1 || fail=1
tail -1 $E/validate.log
python3 $G/retrieval.py http://127.0.0.1:$PORT $E/retrieval.json 131072 > $E/retrieval.log 2>&1 || fail=1
cat $E/retrieval.log
python3 - $E/retrieval.json <<'PY' || fail=1
import json, sys
r = json.load(open(sys.argv[1]))
bad = [x for x in r if not x.get("retrieval_ok")]
print("RETRIEVAL", "OK" if r and not bad else "FAILED", len(r), "cases")
sys.exit(1 if bad or not r else 0)
PY
# Back to a short prompt after the near-limit one.
curl -s -m 600 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"Say hello in French. One word."}],"max_tokens":512,"temperature":0,"reasoning_effort":"low"}' > $E/after-long.json
python3 -c "import json,sys; d=json.load(open('$E/after-long.json')); c=d['choices'][0]['message'].get('content',''); print('AFTER_LONG', repr(c), d['choices'][0]['finish_reason']); sys.exit(0 if 'onjour' in c else 1)" || fail=1
curl -s http://127.0.0.1:$PORT/stats > $E/stats-end.json
[ $fail = 0 ] && echo FINAL_OK || echo FINAL_FAILED
exit $fail
