#!/bin/bash
set -eu
cd "$(dirname "$0")"
for q in "$@"; do
    if pgrep -x 'ninfer-serve|ninfer-perplexi|ninja|nvcc'; then exit 1; fi
    if [[ $q != GSQ && ! -f $HOME/ninfer-lab/models/qwen4-ud35/Qwen4-35B-A3B-UD3.5-$q-ninfer-v4.ninfer ]]; then
        bash ../convert.sh "$q"
    fi
    if [[ ! -f $q/ppl/report.json ]]; then
        python3 -u measure.py "$q" ppl || { tail -15 "$q/ppl.log"; exit 1; }
    fi
    mode=short
    if [[ $q = GSQ ]]; then mode=full; fi
    python3 -u measure.py "$q" "$mode" >"$q-measure.log" 2>&1 || { tail -20 "$q-measure.log"; exit 1; }
    sed -n '/^def median_sorted/,/^FAIL freeze-coding/p; /^QUALITY /p; /_384 200 /p; /_1024 200 /p; /_512 200 /p' "$q-measure.log"
done
