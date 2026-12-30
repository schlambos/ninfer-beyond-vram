#!/bin/bash
# deploy_final.sh ARTIFACT: switch the live launcher to ARTIFACT and start the service. The graft
# manifest stays the one the launcher already names, because the refit on this artifact selected
# it again. Keeps the previous launcher and log. Nothing is stopped here: the launcher refuses to
# start when the port or the GPU is in use, so any test server must already be gone.
set -e
A=$1
O=/home/matt/nemochonk-opt
L=$O/serve-stq.sh
[ -f "$O/serve-stq.sh.before-dense6" ] || cp -p "$L" "$O/serve-stq.sh.before-dense6"
[ -f "$O/quality/serve-stq.log.before-dense6" ] || cp -p "$O/serve-stq.log" "$O/quality/serve-stq.log.before-dense6" 2>/dev/null || true
python3 - "$A" <<'PY'
import re, sys
artifact = sys.argv[1]
path = "/home/matt/nemochonk-opt/serve-stq.sh"
s = open(path).read()
s, n = re.subn(r"^# Nano Unbound: .*$",
               "# Nano Unbound: dense6 (six-bit dense from the Unbound source) with graft t650_cf010",
               s, count=1, flags=re.M)
assert n == 1
s, n = re.subn(r"^M=\$\{STQ_MODEL:-.*\}$", "M=${STQ_MODEL:-" + artifact + "}", s, count=1, flags=re.M)
assert n == 1
open(path, "w").write(s)
PY
bash -n "$L"
bash "$L"
