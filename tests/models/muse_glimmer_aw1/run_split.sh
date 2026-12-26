#!/bin/bash
# AW1 Glimmer: CPU+GPU row split sweep (item 4) under monitored power. Each case: plain and
# DFlash2 5-draft chain, 192 tokens, pinned date; exactness against the share-0 plain run and the
# 25-Dec reference; sustained telemetry every 2 s (pkg temp, avg/max MHz, package power, limits,
# throttle counters) into telemetry.csv.
set -u
cd /home/matt/ninfer-lab/glimmer-run
P=/home/matt/ninfer-lab/evidence/glimmer-20261225/probes
E=/home/matt/ninfer-lab/evidence/glimmer-20261225/split-sweep
mkdir -p $E
BIN=/home/matt/ninfer-lab/build/glimmer-base/apps/ninfer
fail() { echo "ABORT: $*"; echo SPLIT_DONE; exit 1; }
strings $BIN | grep -q NINFER_HOST_GPU_SHARE || fail "binary lacks the split"
grep -q "job.split && workspace" /home/matt/ninfer-lab/src/glimmer-aw1/src/models/muse_glimmer/host_rows.cpp || fail "source lacks the split"
echo "binary $(sha256sum $BIN | cut -c1-16) $(stat -c %y $BIN | cut -c1-19)"

# Telemetry: root-free sources only (package power from the regular RAPL counter is root-only here;
# the GPU's power and the pkg temperature are not).
throttle() { cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count 2>/dev/null || echo na; }
(
  echo "time,pkg_temp_C,avg_mhz,max_mhz,mmio_long_W,mmio_short_W,pkg_throttle_count,gpu_W,gpu_C,gpu_mhz,gpu_throttle"
  while :; do
    t=$(( $(cat /sys/class/thermal/thermal_zone$(grep -l x86_pkg_temp /sys/class/thermal/thermal_zone*/type | sed 's/.*zone\([0-9]*\).*/\1/')/temp) / 1000 ))
    mhz=$(awk '/MHz/{s+=$4;n++; if($4>m)m=$4} END{printf "%d,%d", s/n, m}' /proc/cpuinfo)
    l0=$(( $(cat /sys/class/powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw) / 1000000 ))
    l1=$(( $(cat /sys/class/powercap/intel-rapl-mmio:0/constraint_1_power_limit_uw) / 1000000 ))
    g=$(nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.sm,clocks_event_reasons.active --format=csv,noheader,nounits | tr -d ' ')
    echo "$(date +%H:%M:%S),$t,$mhz,$l0,$l1,$(throttle),$g"
    sleep 2
  done
) > $E/telemetry.csv &
TEL=$!
trap "kill $TEL 2>/dev/null" EXIT

ids() { grep "generated ids" "$P/$1.log" | sed "s/.*generated ids *//"; }
cmp() { [ "$(ids "$1")" = "$(ids "$2")" ] && echo SAME || echo DIFF; }
limits() { echo "mmio $(( $(cat /sys/class/powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw)/1000000 ))/$(( $(cat /sys/class/powercap/intel-rapl-mmio:0/constraint_1_power_limit_uw)/1000000 ))W"; }
window() {  # telemetry summary between two times
  awk -F, -v a="$1" -v b="$2" 'NR>1 && $1>=a && $1<=b {n++; t+=$2; if($2>tm)tm=$2; m+=$3; g+=$9} END{if(n) printf "pkg %d C avg / %d max, %d MHz avg, gpu %.0f W", t/n, tm, m/n, g/n}' $E/telemetry.csv
}
for share in 0 0.08 0.13 0.18; do
  for spec in "none 0" "dflash2 5"; do
    set -- $spec
    n=split-s$share-$1
    before=$(limits); t0=$(date +%H:%M:%S)
    NINFER_HOST_GPU_SHARE=$share NEW=192 ./glimmer_probe.sh $n 10 $1 $2 > /dev/null
    t1=$(date +%H:%M:%S); after=$(limits)
    ref=split-s0-none
    printf "share %-5s %-8s %5s tok/s  accept/round %5s  cpu %8s  vs share-0 plain %s  vs 25-Dec %s  [%s -> %s] [%s]\n" \
      $share $1 "$(grep -E '^summary +decode speed' $P/$n.log | awk '{print $4}')" \
      "$(grep -E '^summary +dflash2 acceptance length' $P/$n.log | awk '{print $5}')" \
      "$(grep -oE '[0-9.]+ s on the CPU' $P/$n.log | awk '{print $1"s"}')" \
      "$(cmp $ref $n)" "$(cmp p-hl10 $n)" "$before" "$after" "$(window $t0 $t1)"
  done
done
echo "throttle count end: $(throttle)"
echo SPLIT_DONE
