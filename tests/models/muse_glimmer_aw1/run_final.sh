#!/bin/bash
# AW1 Glimmer final validation: perplexity done -> server at the largest context that starts ->
# validation suite -> 14-case Inkling workload replay. Telemetry throughout.
set -u
G=/home/matt/ninfer-lab/glimmer-run
E=/home/matt/ninfer-lab/evidence/glimmer-20261225/final
mkdir -p $E
cd $G
#while ! grep -q PPL_DONE $G/ppl.out 2>/dev/null; do sleep 15; done
cat $G/ppl.out > $E/ppl.txt
export NINFER_DEVICE_PROFILES=$G/device-profiles.json
SERVE=/home/matt/ninfer-lab/build/glimmer-base/apps/ninfer-serve
CFG=$G/glimmer-aw1.ini
zone=$(grep -l x86_pkg_temp /sys/class/thermal/thermal_zone*/type | sed 's#/type##')
( echo "time,pkg_temp_C,avg_mhz,max_mhz,throttle_count,gpu_W,gpu_mem_MiB"
  while :; do
    echo "$(date +%H:%M:%S),$(( $(cat $zone/temp)/1000 )),$(awk '/MHz/{s+=$4;n++;if($4>m)m=$4} END{printf "%d,%d",s/n,m}' /proc/cpuinfo),$(cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count),$(nvidia-smi --query-gpu=power.draw,memory.used --format=csv,noheader,nounits | tr -d ' ')"
    sleep 5
  done ) > $E/telemetry.csv &
TEL=$!; trap "kill $TEL 2>/dev/null; kill \$SPID 2>/dev/null" EXIT

start_server() {  # ctx host_layers_from log
  $SERVE --config $CFG --host 127.0.0.1 --port 8080 --max-context $1 --host-layers-from $2 \
    --chat-template $G/template-pinned.jinja > $3 2>&1 &
  SPID=$!
  for i in $(seq 1 120); do
    curl -sf -m 2 http://127.0.0.1:8080/v1/models > /dev/null && return 0
    kill -0 $SPID 2>/dev/null || return 1
    sleep 2
  done
  return 1
}
stop_server() { kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; sleep 3; }

# Context ladder: the largest context that starts with the drafter AND keeps the two prefill
# streaming slots (else prompts read on the CPU at ~15 tok/s); fewer GPU layers free the room.
CTX=; HL=
for spec in "131072 6" "131072 4" "65536 8" "65536 6" "32768 10"; do
  set -- $spec
  if start_server $1 $2 $E/serve-ctx$1-hl$2.log; then
    if grep -q "no room for two" $E/serve-ctx$1-hl$2.log; then
      echo "ctx $1 hl $2 started but without prefill slots"; stop_server; continue
    fi
    CTX=$1; HL=$2; echo "server up: ctx $1, host layers from $2"; break
  fi
  echo "ctx $1 hl $2 did not start: $(grep -iE "error|need" $E/serve-ctx$1-hl$2.log | tail -1 | cut -c1-200)"
  stop_server
done
[ -n "$CTX" ] || { echo "NO SERVER CONFIG STARTED"; echo FINAL_DONE; exit 1; }
grep -E "Muse Glimmer|weights|KV|workspace|free|DFlash2" $E/serve-ctx$CTX-hl$HL.log | head -12
python3 $G/validate.py http://127.0.0.1:8080 $E/validate.json $CTX > $E/validate.log 2>&1
cat $E/validate.log
# Long-context retrieval at the largest validated context (beyond 32K) if it started there.
if [ "$CTX" -gt 32768 ]; then
  python3 - "$CTX" > $E/longctx.log 2>&1 <<'PY'
import json, random, sys, time, urllib.request
ctx = int(sys.argv[1]); target = ctx - 2048
random.seed(9)
words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike".split()
secret = random.randint(100000, 999999)
half = " ".join(random.choice(words) for _ in range(int(target / 2 / 1.3)))
doc = half + f" The secret code is {secret}. " + half
body = {"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": doc + "\n\nWhat is the secret code? Reply with the number only."}],
        "max_tokens": 32, "temperature": 0, "reasoning_effort": "low"}
t0 = time.time()
r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(body).encode(),
                           headers={"Content-Type": "application/json"}), timeout=7200)
d = json.loads(r.read()); dt = time.time() - t0
text = d["choices"][0]["message"].get("content", "")
print(json.dumps({"case": f"longctx-{ctx}", "prompt_tokens": d["usage"]["prompt_tokens"], "total_s": round(dt, 1),
                  "prefill_tok_s": round(d["usage"]["prompt_tokens"] / dt, 1), "retrieval_ok": str(secret) in text,
                  "content": text[:80]}))
PY
  cat $E/longctx.log
fi
# 14-case Inkling workload replay through the same client the incumbent used.
# The incumbent's client, unchanged except: requests from AW1's copy, the model renamed (the
# requests name inkling-2-mini), and /stats tolerated where the server has none.
sed -e 's#^OLD = .*#OLD = "/home/matt/ninfer-lab/glimmer-run/reference-requests"#' \
    -e 's#        body = json.load(fh)#        body = json.load(fh); body["model"] = "muse-glimmer-1.5"#' \
    /home/matt/ninfer-lab/evidence/deep-cuda-sprint-20261223T232119Z/src/replay_local.py > $G/replay_local.py
python3 $G/replay_local.py http://127.0.0.1:8080 $E/replay > $E/replay.log 2>&1
tail -25 $E/replay.log
stop_server
echo "SERVER_CTX=$CTX SERVER_HL=$HL" > $E/chosen.txt
echo FINAL_DONE
