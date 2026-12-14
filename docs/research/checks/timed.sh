#!/usr/bin/env bash
# A command timed with the load beside it on record: run under a memory cap with no swap, in a
# systemd scope, its exit code, wall-clock and the scope's peak (every worker and the page cache
# counted) written to LOG with the free memory, the load and the graphics card before it. Every
# process over 20% of a core goes to LOG.samples as top reads it each second, the share of that
# second and not of the process's life, so a burst of a long-lived job shows too; every process
# over 300 MB resident goes to LOG.memory, in KiB as ps gives it; and the graphics card's use,
# memory, clock, draw and software power cap go to LOG.card each second, since a capped card runs
# at a fraction of its clock. The samplers stop after TIMED_SPAN_S seconds, 7200 unless set.
#
#   bash docs/research/checks/timed.sh LOG MEMMAX COMMAND...
#   bash docs/research/checks/timed.sh run.log 12G python docs/research/checks/layer_times.py
#   TIMED_SPAN_S=90000 bash docs/research/checks/timed.sh run.log 16G python build.py
set -u
log=$1; cap=$2; shift 2
span=${TIMED_SPAN_S:-7200}
{ echo "start $(date -Is)"; free -m | sed -n 2p; uptime
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null \
    || echo "no graphics card read"
  echo "cmd: $*"; } > "$log"
LC_ALL=C timeout "$span" top -b -c -d 1 -w 400 \
  | awk '/^top -/ {t = $3} $1 ~ /^[0-9]+$/ && $9 + 0 > 20 {print t, $0; fflush()}' \
  > "$log.samples" &
cpu=$!
timeout "$span" bash -c 'while :; do t=$(date +%T); ps -eo pid,ppid,rss,args --no-headers \
  | awk -v t="$t" "\$3>300000 {print t, \$0}" | cut -c1-220; sleep 1; done' > "$log.memory" &
memory=$!
timeout "$span" nvidia-smi --format=csv,noheader -l 1 --query-gpu=timestamp,utilization.gpu,\
memory.used,clocks.gr,power.draw,clocks_event_reasons.sw_power_cap > "$log.card" 2>/dev/null &
card=$!
trap 'kill $cpu $memory $card 2>/dev/null' EXIT
systemd-run --user --scope -q -p MemoryMax="$cap" -p MemorySwapMax=0 bash -c '
  cg=$(cut -d: -f3 /proc/self/cgroup); s=$(date +%s%N); "$@"; e=$?
  echo "EXIT=$e"; echo "wall_ms=$(( ($(date +%s%N) - s) / 1000000 ))"
  echo "scope_peak_bytes=$(cat /sys/fs/cgroup$cg/memory.peak)"; exit $e' _ "$@" >> "$log" 2>&1
echo "EXIT_SCOPE=$?" >> "$log"
