#!/bin/bash
# AW1 Glimmer batch 5: fresh baseline (pinned date), DFlash2 chains vs trees, adaptive width.
cd /home/matt/ninfer-lab/glimmer-run
P=/home/matt/ninfer-lab/evidence/glimmer-20261225/probes
ids() { grep "generated ids" "$P/$1.log" | sed "s/.*generated ids *//"; }
val() { grep -E "^summary +$2" "$P/$1.log" | head -1 | awk '{print $(NF-1)}'; }
row() {
  local same=-; [ -n "${2:-}" ] && { [ "$(ids "$1")" = "$(ids "$2")" ] && same=SAME || same=DIFF; }
  printf "%-12s decode %5s tok/s  accept/round %5s  rounds %4s  cpu %8s  vs plain %s\n" "$1" \
    "$(val "$1" 'decode speed')" "$(val "$1" 'dflash2 acceptance length')" \
    "$(grep -E '^summary +dflash2 rounds' "$P/$1.log" | awk '{print $NF}')" \
    "$(grep -oE '[0-9.]+ s on the CPU' "$P/$1.log" | awk '{print $1"s"}')" "$same"
}
uptime
NEW=192 ./glimmer_probe.sh b5-plain 10 none 0 > /dev/null; row b5-plain
for dt in 5 7 15; do
  NEW=192 ./glimmer_probe.sh b5-c$dt 10 dflash2 $dt > /dev/null; row b5-c$dt b5-plain
done
for tr in 7 11 15 23 31; do
  NEW=192 ./glimmer_probe.sh b5-t$tr 10 dflash2 7 --draft-tree $tr > /dev/null; row b5-t$tr b5-plain
done
# Adaptive width (drop --no-draft-probes, which the probe adds for fixed widths).
ADAPT=1 NEW=192 ./glimmer_probe.sh b5-adapt 10 dflash2 15 > /dev/null
row b5-adapt b5-plain
uptime
echo BATCH5_DONE
