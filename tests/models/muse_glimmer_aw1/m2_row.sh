#!/bin/bash
# Summary line of an m2_probe.sh run, compared with a reference run's token ids (SAME/DIFF/EMPTY).
P=${OUT:-/home/matt/ninfer-lab/evidence/glimmer-m2-20261226T1440Z/probes}
ids() { grep "generated ids" "$P/$1.log" | sed "s/.*generated ids *//"; }
val() { grep -E "^summary +$2" "$P/$1.log" | head -1 | awk '{print $(NF-1)}'; }
same=-
if [ -n "${2:-}" ]; then
  a=$(ids "$1"); b=$(ids "$2")
  if [ -z "$a" ] || [ -z "$b" ]; then same=EMPTY; elif [ "$a" = "$b" ]; then same=SAME; else same=DIFF; fi
fi
printf "%-22s exit %-3s prefill %7s decode %6s tok/s accept %5s ids %4s vs %s: %s  free %s\n" "$1" \
  "$(grep -oE 'exit=[0-9]+' "$P/$1.log" | cut -d= -f2)" "$(val "$1" 'prefill speed')" "$(val "$1" 'decode speed')" \
  "$(val "$1" 'dflash2 acceptance length')" "$(ids "$1" | wc -w)" "${2:-}" "$same" \
  "$(grep -E '^summary +free after startup' "$P/$1.log" | awk '{print $(NF-1),$NF}')"
