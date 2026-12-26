#!/usr/bin/env bash
# Run one heavy command at low priority on cores 0-7, one at a time.
# Exit 75 without running it when the machine is in use, the disk is low, or
# another lane command runs. Exit 124 or 137: the command ran longer than
# LANE_TIMEOUT (90m by default). Any other exit code is the command's own.
set -euo pipefail

MAX_BUSY_CORES=8
MIN_FREE_GB=150

if [ $# -eq 0 ]; then
  echo "usage: lane.sh <command> [args...]" >&2
  exit 2
fi

yield() {
  echo "lane: yield: $1" >&2
  exit 75
}

# Whole-system CPU use over two seconds, in cores, rounded up. The load average
# is no help here: it stays high for minutes after the lane's own last build.
busy_cores() {
  local _ user nice system idle iowait irq softirq steal rest
  local busy0 total0 busy1 total1 total
  read -r _ user nice system idle iowait irq softirq steal rest < /proc/stat
  busy0=$((user + nice + system + irq + softirq + steal))
  total0=$((busy0 + idle + iowait))
  sleep 2
  read -r _ user nice system idle iowait irq softirq steal rest < /proc/stat
  busy1=$((user + nice + system + irq + softirq + steal))
  total1=$((busy1 + idle + iowait))
  total=$((total1 - total0))
  echo $((((busy1 - busy0) * $(nproc --all) + total - 1) / total))
}

# Match on the process name first: a shell whose command line only mentions
# these programs is not a game. awk reads to the end, because an early exit
# kills ps with SIGPIPE, and pipefail then ends this script with 141.
games=$(ps -eo comm=,args= | awk '
  $1 == "reaper" && /SteamLaunch AppId=/ { game = "a Steam game runs" }
  $1 ~ /^wineserver/ { game = "a Wine or Proton program runs" }
  END { if (game) print game }')
[ -n "$games" ] && yield "$games"
if command -v gamemoded > /dev/null && [[ "$(gamemoded -s 2> /dev/null || true)" == *"is active"* ]]; then
  yield "GameMode is active"
fi

free_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
[ "$free_gb" -lt "$MIN_FREE_GB" ] && yield "only ${free_gb} GB free, the lane needs ${MIN_FREE_GB}"

busy=$(busy_cores)
[ "$busy" -gt "$MAX_BUSY_CORES" ] && yield "${busy} cores are busy"

# The profiling profile keeps debug symbols, about 300 MB for each test binary.
export CARGO_PROFILE_PROFILING_DEBUG="${CARGO_PROFILE_PROFILING_DEBUG:-false}"
export CARGO_PROFILE_PROFILING_STRIP="${CARGO_PROFILE_PROFILING_STRIP:-true}"

# -o keeps the lock out of the command, so a daemon it starts cannot hold it.
lock="${XDG_RUNTIME_DIR:-/tmp}/issue-loop.lane"
code=0
limit="${LANE_TIMEOUT:-90m}"
flock -n -o -E 75 "$lock" timeout -k 30 "$limit" nice -n 15 taskset -c 0-7 "$@" || code=$?
[ "$code" -eq 75 ] && echo "lane: yield: another lane command runs" >&2
[ "$code" -eq 124 ] && echo "lane: stopped after ${limit}" >&2
exit "$code"
