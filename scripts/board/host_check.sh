#!/usr/bin/env bash
# Board-level isolation and environment record, before and after every block.
# Run on the Jetson itself, OUTSIDE the lpcv container, before and after a session:
#     bash ~/project/scripts/board/host_check.sh before M2S1
#     bash ~/project/scripts/board/host_check.sh after  M2S1
# Arguments: <before|after|check> [session id]. Appends to results/board/host_checks.txt and, outside the
# container, saves the hostname to .board. Inside the container (run_session.sh does this, best effort) it
# only appends, labelled "in-container", and never touches .board (the container hostname is not the board).
# Read-only: changes no board setting.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/results/board/host_checks.txt"
mkdir -p "$(dirname "$OUT")"
WHERE=host
if [ -n "${LPCV_POWER_MODE:-}" ]; then WHERE=in-container; else hostname > "$ROOT/.board"; fi
{
  echo "===== host check: ${1:-check} session=${2:-none} where=$WHERE  $(date -Is)"
  echo "hostname:      $(hostname)"
  echo "board:         $(cat "$ROOT/.board" 2>/dev/null)"
  echo "model:         $(tr -d '\0' < /proc/device-tree/model 2>/dev/null)"
  echo "L4T:           $(head -n 1 /etc/nv_tegra_release 2>/dev/null)"
  echo "JetPack:       $(dpkg-query -W -f='${Version}' nvidia-jetpack 2>/dev/null || echo n/a)"
  echo "power mode:    $(nvpmodel -q 2>/dev/null | tr '\n' ' ' || echo 'n/a (query only)')"
  echo "--- uptime (load average must be near zero)"
  uptime
  echo "--- who (no one else may be measuring)"
  who
  echo "--- top CPU processes"
  ps aux --sort=-%cpu | head -n 8
  echo "--- thermal zones (millidegrees C)"
  for z in /sys/devices/virtual/thermal/thermal_zone*; do
    echo "$(cat "$z/type" 2>/dev/null) $(cat "$z/temp" 2>/dev/null)"
  done
  echo "--- fan PWM"
  cat /sys/class/hwmon/hwmon*/pwm1 2>/dev/null || echo n/a
  echo
} 2>&1 | tee -a "$OUT"
