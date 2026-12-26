#!/bin/bash
# AW1 Glimmer: install the 6x3 tile kernel + thermal patch, build, gate, then sweep threads and
# spin windows under telemetry.
set -u
R=/home/matt/ninfer-lab/src/glimmer-aw1
G=/home/matt/ninfer-lab/glimmer-run
P=/home/matt/ninfer-lab/evidence/glimmer-20261225/probes
E=/home/matt/ninfer-lab/evidence/glimmer-20261225/thermal-sweep
mkdir -p $E
cp $G/gguf_cpu_q4k_tiled.next.cpp $R/src/ops/moe_experts/gguf_cpu_q4k_tiled.cpp
cd $R && python3 /home/matt/ninfer-lab/patch_thermal.py || { echo "PATCH FAILED"; echo THERMAL_DONE; exit 1; }
grep -q "NINFER_Q4K_ROWS 6" src/ops/moe_experts/gguf_cpu_q4k_tiled.cpp || { echo "kernel not 6x3"; echo THERMAL_DONE; exit 1; }
source /home/matt/ninfer-lab/config/env.sh
cmake --build /home/matt/ninfer-lab/build/glimmer-base -j12 --target ninfer ninfer-serve ninfer-perplexity > /home/matt/ninfer-lab/build/b11.log 2>&1
echo "BUILD_EXIT=$?"; grep -E " error" /home/matt/ninfer-lab/build/b11.log | head -5
cmake --build /home/matt/ninfer-lab/build/glimmer-test -j12 --target ninfer_aw1_q4k_tiled_test ninfer_aw1_host_rows_exact > /home/matt/ninfer-lab/build/t11.log 2>&1
echo "TEST_BUILD_EXIT=$?"
GG=/home/matt/ninfer-lab/models/glimmer/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
/home/matt/ninfer-lab/build/glimmer-test/tests/ninfer_aw1_q4k_tiled_test $GG 30 16 | head -1
for l in 20 51; do /home/matt/ninfer-lab/build/glimmer-test/tests/ninfer_aw1_host_rows_exact $GG $l | tail -1; done
cd $G
# Telemetry as in run_split.sh.
zone=$(grep -l x86_pkg_temp /sys/class/thermal/thermal_zone*/type | sed 's#/type##')
(
  echo "time,pkg_temp_C,avg_mhz,max_mhz,throttle_count,gpu_W"
  while :; do
    echo "$(date +%H:%M:%S),$(( $(cat $zone/temp)/1000 )),$(awk '/MHz/{s+=$4;n++;if($4>m)m=$4} END{printf "%d,%d",s/n,m}' /proc/cpuinfo),$(cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count),$(nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits | tr -d ' ')"
    sleep 2
  done
) > $E/telemetry.csv &
TEL=$!; trap "kill $TEL 2>/dev/null" EXIT
ids() { grep "generated ids" "$P/$1.log" | sed "s/.*generated ids *//"; }
window() { awk -F, -v a="$1" -v b="$2" 'NR>1 && $1>=a && $1<=b {n++; t+=$2; if($2>tm)tm=$2; m+=$3; if(n==1)c0=$5; c1=$5} END{if(n) printf "pkg %d C avg / %d max, %d MHz, throttle +%d", t/n, tm, m/n, c1-c0}' $E/telemetry.csv; }
run() {  # name env... -- spec dt
  local n=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local t0=$(date +%H:%M:%S)
  env "${envs[@]}" NEW=192 ./glimmer_probe.sh $n 10 "$@" > /dev/null
  local t1=$(date +%H:%M:%S)
  [ "$(ids p-hl10)" = "$(ids $n)" ] && m=SAME || m=DIFF
  printf "%-22s %5s tok/s  cpu %8s  vs 25-Dec %s  [%s]\n" "$n" \
    "$(grep -E '^summary +decode speed' $P/$n.log | awk '{print $4}')" \
    "$(grep -oE '[0-9.]+ s on the CPU' $P/$n.log | awk '{print $1"s"}')" "$m" "$(window $t0 $t1)"
  sleep 20  # let the package cool a little between runs
}
run th-plain-default X=1 -- none 0
run th-d5-default X=1 -- dflash2 5
for spin in 200000 20000 500; do run th-d5-spin$spin NINFER_HOST_ROWS_SPIN_US=$spin -- dflash2 5; done
for thr in 8 12 20; do run th-d5-t$thr NINFER_HOST_ROWS_THREADS=$thr -- dflash2 5; done
run th-d5-share0 NINFER_HOST_GPU_SHARE=0 -- dflash2 5
run th-d7-default X=1 -- dflash2 7
run th-t7-default X=1 -- dflash2 7 --draft-tree 7
echo THERMAL_DONE
