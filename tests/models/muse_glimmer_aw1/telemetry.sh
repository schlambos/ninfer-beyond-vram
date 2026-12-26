#!/bin/bash
# 2 s telemetry to $1: package temp, mean/max MHz of the pool's cores, throttle count, both RAPL
# long-term limits (uW), package energy (uJ), GPU W / util / MiB.
z=$(grep -l x86_pkg_temp /sys/class/thermal/thermal_zone*/type | sed 's#/type##')
echo "time,pkg_C,avg_mhz,max_mhz,pkg_throttle,rapl_pl1_uw,mmio_pl1_uw,energy_uj,gpu_W,gpu_util,gpu_MiB" > "$1"
while :; do
  echo "$(date +%H:%M:%S),$(( $(cat $z/temp)/1000 )),$(awk '/MHz/{s+=$4;n++;if($4>m)m=$4} END{printf "%d,%d",s/n,m}' /proc/cpuinfo),$(cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count),$(cat /sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw),$(cat /sys/class/powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw),$(cat /sys/class/powercap/intel-rapl:0/energy_uj 2>/dev/null || echo NA),$(nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')" >> "$1"
  sleep 2
done
