#!/usr/bin/env bash
# One measurement session on the Jetson, inside lpcv, with the board to yourself.
#
#   bash scripts/board/run_session.sh --session M2S1 --seed 0                 # session 1, default order
#   bash scripts/board/run_session.sh --session M2S2 --seed 0 --reverse       # session 2, reversed order
#   bash scripts/board/run_session.sh --session M2S3 --seed 0 --rotate 3      # session 3, rotated order
#   bash scripts/board/run_session.sh --session M2S1 engines/a.engine ...     # explicit engines (re-run a failed one)
#
# What it does (the original protocol, unchanged: fresh process per engine, 60 s apart):
#   1. checks 15 W, the power log and helper, that the GPU is idle; in-container host check "before"
#   2. bench_trt.py --run-type final for every engine, PAUSE s apart (a failed or telemetry-warned run is
#      retried once after a pause; the failed attempt's row stays, marked attempt=1 with its warning)
#   3. a drift run of the baseline engine (bench_trt.py --run-type drift)
#   4. in-container host check "after", then a table of this session's rows
# Output layout: results/board/{efficiency.csv,energy_windows.csv,power.log,host_checks.txt,
# latency_raw/,runs/,session_<id>.log}. The session id is in the log name, every CSV row, every run JSON,
# every host-check header and .last_session.
#
# Engine list (when none is given): every engines/*_vd*_fp16.engine and engines/*_vd*_int8.engine, sorted by
# name. Options:
#   --session ID     session id (default S<timestamp>); use the same id for the outside-container host checks
#   --seed N         keep only engines trained with seed N (name contains vd<epochs>s<N>_); timing does not
#                    depend on the weights, so session runs use --seed 0 and seed 1 is only for run_eval.sh
#   --baseline X     drift-run engine: a path or a glob inside engines/ (default: yolo26m_vd*s0_*_fp16.engine)
#   --reverse        reverse the engine order
#   --rotate K       rotate the (after --reverse) order left by K positions, so the first K go last
#   --pause S        pause between engines (default 60), --initial-pause S (default 60)
#   --no-retry       do not retry a failed run
#   --list           print the order, the time estimate and exit
#   --canary E       run engine E first (run type "canary", not a result row): the clock and latency reference
#                    of the session (engines/yolo26m_576x1024_fp16.engine, the Nov 5 first-round engine, 31.3 ms P99)
#   --clock-max MHZ  cap mode (same as CLOCK_MAX_MHZ=MHZ): stop the session right after the canary (or the first
#                    engine, without --canary) if its GPU clock under load is above MHZ, e.g. 625 for the 15 W cap
#   --clock-tol MHZ  regime tolerance (default 50, CLOCK_TOL_MHZ)
#   --no-clock-gate  record the clocks, gate nothing (CLOCK_GATE=off)
# Clock gate (every run: GPU clock = median over the inference window's samples at >= 50% GPU load, from the
# window's own power-log lines, see clocks.py). The reference is the canary's clock, else the first engine's.
#   regime mode (default): every later run must be within the tolerance of the reference; a run outside it
#                          (or with no clock) makes the session end "has problems". Nothing is stopped.
#   cap mode:              the reference above the cap stops the session at once ("has problems"); later runs
#                          above the cap or outside the tolerance make it end "has problems".
# Environment: BOARD (default: .board written by host_check.sh), POWER_DIR, PYTHON (default python3),
#   BENCH (default scripts/board/bench_trt.py), SKIP_ENV_CHECKS=1 (laptop plumbing test only: skips the lpcv,
#   GPU and power-helper checks, and turns the clock gate off unless CLOCK_GATE is set), CLOCK_GATE
#   (regime|cap|off; default cap when a cap is given, else regime), CLOCK_MAX_MHZ, CLOCK_TOL_MHZ.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
BENCH="${BENCH:-$ROOT/scripts/board/bench_trt.py}"
POWER_DIR="${POWER_DIR:-/course-data/assignment2}"
CANON="$POWER_DIR/power_window.py"
PAUSE="${PAUSE:-60}"
INITIAL_PAUSE="${INITIAL_PAUSE:-60}"
SESSION="${SESSION:-S$(date +%Y%m%d-%H%M%S)}"
BASELINE="${BASELINE:-yolo26m_vd*s0_*_fp16.engine}"
SEED=""; REVERSE=0; ROTATE=0; RETRY=1; LISTONLY=0
SKIP="${SKIP_ENV_CHECKS:-0}"
CANARY=""
CLOCK_MAX="${CLOCK_MAX_MHZ:-}"
CLOCK_TOL="${CLOCK_TOL_MHZ:-50}"
CLOCK_GATE="${CLOCK_GATE:-}"
CLOCKS_PY="$ROOT/scripts/board/clocks.py"

ENGINES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --canary) CANARY="$2"; shift 2;;
    --clock-max) CLOCK_MAX="$2"; shift 2;;
    --clock-tol) CLOCK_TOL="$2"; shift 2;;
    --no-clock-gate) CLOCK_GATE=off; shift;;
    --session) SESSION="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --baseline) BASELINE="$2"; shift 2;;
    --reverse) REVERSE=1; shift;;
    --rotate) ROTATE="$2"; shift 2;;
    --pause) PAUSE="$2"; shift 2;;
    --initial-pause) INITIAL_PAUSE="$2"; shift 2;;
    --no-retry) RETRY=0; shift;;
    --list) LISTONLY=1; shift;;
    -h|--help) sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 0;;
    -*) echo "unknown option $1"; exit 2;;
    *) ENGINES+=("$1"); shift;;
  esac
done

# ---- engine list and order --------------------------------------------------
if [ ${#ENGINES[@]} -eq 0 ]; then
  while IFS= read -r f; do ENGINES+=("$f"); done < <(
    ls "$ROOT"/engines/*_vd*_fp16.engine "$ROOT"/engines/*_vd*_int8.engine 2>/dev/null | sort)
  if [ -n "$SEED" ]; then
    kept=(); for e in "${ENGINES[@]}"; do [[ "$(basename "$e")" =~ _vd[0-9]+s${SEED}_ ]] && kept+=("$e"); done
    ENGINES=("${kept[@]+"${kept[@]}"}")
  fi
fi
[ ${#ENGINES[@]} -gt 0 ] || { echo "no engines (VisDrone engines are *_vd*_fp16.engine / *_vd*_int8.engine): run scripts/board/build_all.sh first"; exit 1; }
if [ "$REVERSE" = 1 ]; then
  rev=(); for ((i=${#ENGINES[@]}-1; i>=0; i--)); do rev+=("${ENGINES[$i]}"); done; ENGINES=("${rev[@]}")
fi
if [ "$ROTATE" -gt 0 ]; then
  k=$((ROTATE % ${#ENGINES[@]})); ENGINES=("${ENGINES[@]:$k}" "${ENGINES[@]:0:$k}")
fi
# baseline for the drift run
BASE=""
if [ -f "$BASELINE" ]; then BASE="$BASELINE"; else
  BASE="$(ls $ROOT/engines/$BASELINE 2>/dev/null | sort | head -n 1)"
fi
[ -n "$BASE" ] && [ -f "$BASE" ] || { echo "baseline engine '$BASELINE' not found in engines/ (set --baseline)"; exit 1; }
if [ -n "$CANARY" ] && [ ! -f "$CANARY" ]; then
  if [ -f "$ROOT/engines/$CANARY" ]; then CANARY="$ROOT/engines/$CANARY"; else echo "canary engine '$CANARY' not found"; exit 1; fi
fi
# clock gate mode
if [ -z "$CLOCK_GATE" ]; then
  if [ -n "$CLOCK_MAX" ]; then CLOCK_GATE=cap; elif [ "$SKIP" = 1 ]; then CLOCK_GATE=off; else CLOCK_GATE=regime; fi
fi
case "$CLOCK_GATE" in
  regime|off) ;;
  cap) [ -n "$CLOCK_MAX" ] || { echo "CLOCK_GATE=cap needs --clock-max MHZ (or CLOCK_MAX_MHZ)"; exit 2; };;
  *) echo "CLOCK_GATE='$CLOCK_GATE' (expected regime, cap or off)"; exit 2;;
esac
case "$CLOCK_GATE" in
  cap) GATE_TXT="cap mode: reference above ${CLOCK_MAX} MHz stops the session; later runs above it or outside +/-${CLOCK_TOL} MHz of the reference are problems";;
  regime) GATE_TXT="regime mode: runs outside +/-${CLOCK_TOL} MHz of the reference GPU clock are problems";;
  off) GATE_TXT="off (clocks recorded, nothing gated)";;
esac

N=${#ENGINES[@]}
NC=$N; [ -n "$CANARY" ] && NC=$((N + 1))
EST=$(( (INITIAL_PAUSE + NC * 90 + NC * PAUSE + 90) / 60 ))
echo "session $SESSION: $N engines, order$([ $REVERSE = 1 ] && echo ' reversed')$([ $ROTATE -gt 0 ] && echo " rotated by $ROTATE"), baseline drift run: $(basename "$BASE")"
[ -n "$CANARY" ] && echo "canary first: $(basename "$CANARY") (clock and latency reference)"
echo "clock gate: $GATE_TXT"
printf '  %s\n' "${ENGINES[@]}"
echo "estimated duration: about $((EST + 2)) min (about 90 s per engine run + ${PAUSE} s pauses; earlier runs took 76-87 s)"
[ "$LISTONLY" = 1 ] && exit 0

OUT="$ROOT/results/board"
mkdir -p "$OUT"
LOG="$OUT/session_${SESSION}.log"
if [ -f "$LOG" ] || { [ -f "$OUT/efficiency.csv" ] && grep -q "^$SESSION," "$OUT/efficiency.csv"; }; then
  echo "NOTE: session id $SESSION already has a log or rows; this adds to it (reruns of single engines are fine; a new full session needs a new id)"
fi
exec > >(tee -a "$LOG") 2>&1
BOARD="${BOARD:-$(cat "$ROOT/.board" 2>/dev/null)}"
echo "== session $SESSION  $(date -Is)  board=${BOARD:-?}  log: $LOG"
echo "$SESSION" > "$ROOT/.last_session"
[ -n "$BOARD" ] || echo "WARNING: board hostname unknown (run host_check.sh outside lpcv first)"

if [ "$SKIP" != 1 ]; then
  [ "${LPCV_POWER_MODE:-}" = "15W" ] || { echo "LPCV_POWER_MODE='${LPCV_POWER_MODE:-}' (expected 15W): are you inside lpcv?"; exit 1; }
  [ -f "$CANON" ] || { echo "missing $CANON (the power helper moved? set POWER_DIR=/course-data/<dir>)"; exit 1; }
  [ -f /course-power.log ] || { echo "missing /course-power.log"; exit 1; }
fi

gpu_line() { tail -n 1 /course-power.log 2>/dev/null; }
gpu_idle() { [ "$SKIP" = 1 ] || gpu_line | grep -q "GR3D_FREQ 0%"; }
log_gpu() { echo "[$(date -Is)] $1: $(gpu_line)"; }

for i in 1 2 3; do
  gpu_idle && break
  log_gpu "GPU not idle (try $i/3)"
  [ "$i" = 3 ] && { echo "GPU is busy; ensure no other workload is running (or set SKIP_ENV_CHECKS=1) and retry."; exit 1; }
  sleep 5
done
log_gpu "start, GPU idle"

if [ "$SKIP" != 1 ]; then
  "$PYTHON" "$BENCH" --preflight --power-dir "$POWER_DIR" 2>&1 | grep -E "MISMATCH|matches|imported PowerWindow|test window"
  bash "$ROOT/scripts/board/host_check.sh" before "$SESSION" > /dev/null 2>&1 || echo "(in-container host check failed; the outside one is the record)"
fi

FAILED=()
PROBLEMS=()
STOP=0
REF_MHZ=""
RUNRC=0
run_once() {
  log_gpu "before $*"
  gpu_idle || echo "WARNING: GR3D_FREQ not 0% before this run"
  rm -f "$OUT/.last_run"                       # bench_trt.py names its run record here when it finishes
  "$PYTHON" "$BENCH" --session "$SESSION" --board "${BOARD:-}" --power-dir "$POWER_DIR" "$@"
  RUNRC=$?
}
# Clock gate for the run that just finished ($1: a label). The first run with a clock is the reference.
clock_check() {
  [ "$CLOCK_GATE" = off ] && return 0
  local rec gpu out rc args
  rec="$(cat "$OUT/.last_run" 2>/dev/null)"
  if [ -z "$rec" ] || [ ! -f "$rec" ]; then echo "-- clock: no run record for $1 (the run failed; listed below)"; return 0; fi
  if [ -z "$REF_MHZ" ]; then
    gpu="$("$PYTHON" "$CLOCKS_PY" check --record "$rec" --print-gpu)"
    if [ -z "$gpu" ]; then
      out="$("$PYTHON" "$CLOCKS_PY" check --record "$rec")"; echo "$out"
      PROBLEMS+=("$1: ${out#CLOCK *: }")
      [ "$CLOCK_GATE" = cap ] && { STOP=1; echo "!! CLOCK GATE: the reference run has no clock; stopping the session"; }
      return 0
    fi
    REF_MHZ="$gpu"
    if [ "$CLOCK_GATE" = cap ]; then
      out="$("$PYTHON" "$CLOCKS_PY" check --record "$rec" --cap "$CLOCK_MAX")"; rc=$?
      echo "$out"
      if [ $rc -ne 0 ]; then
        STOP=1; PROBLEMS+=("$1 (reference): ${out#CLOCK *: }")
        echo "!! CLOCK GATE: the reference GPU clock ${REF_MHZ} MHz is above the ${CLOCK_MAX} MHz cap; stopping the session"
        return 0
      fi
    else
      "$PYTHON" "$CLOCKS_PY" check --record "$rec"
    fi
    echo "-- clock reference for this session: ${REF_MHZ} MHz (+/- ${CLOCK_TOL} MHz), from $1"
    return 0
  fi
  args=(--ref "$REF_MHZ" --tol "$CLOCK_TOL"); [ "$CLOCK_GATE" = cap ] && args+=(--cap "$CLOCK_MAX")
  out="$("$PYTHON" "$CLOCKS_PY" check --record "$rec" "${args[@]}")"; rc=$?
  echo "$out"
  [ $rc -ne 0 ] && { PROBLEMS+=("$1: ${out#CLOCK *: }"); echo "!! clock check failed: the session will end 'has problems'"; }
  return 0
}
run() {
  run_once "$@"
  if [ $RUNRC -ne 0 ] && [ "$RETRY" = 1 ]; then
    echo "!! run failed or telemetry warning (exit $RUNRC); retrying once after ${PAUSE}s: $*"
    sleep "$PAUSE"
    run_once "$@"
  fi
  [ $RUNRC -ne 0 ] && { echo "!! run failed (exit $RUNRC): $*"; FAILED+=("$*"); }
  return 0
}
pause() { echo "-- pausing ${1}s"; sleep "$1"; }

pause "$INITIAL_PAUSE"
first=1
if [ -n "$CANARY" ]; then
  run --engine "$CANARY" --run-type canary
  clock_check "canary $(basename "$CANARY" .engine)"
  first=0
fi
for e in "${ENGINES[@]}"; do
  [ "$STOP" = 1 ] && break
  [ $first = 1 ] || pause "$PAUSE"
  first=0
  run --engine "$e" --run-type final
  clock_check "$(basename "$e" .engine)"
done
if [ "$STOP" != 1 ]; then
  pause "$PAUSE"
  run --engine "$BASE" --run-type drift
  clock_check "drift $(basename "$BASE" .engine)"
else
  echo "!! session stopped by the clock gate: no further runs (the rows so far stay)"
fi
log_gpu "end"
[ "$SKIP" = 1 ] || bash "$ROOT/scripts/board/host_check.sh" after "$SESSION" > /dev/null 2>&1 || true

echo
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED RUNS (rerun them with: bash scripts/board/run_session.sh --session $SESSION <engine>; keep the old rows and note them):"
  printf '  %s\n' "${FAILED[@]}"
fi
if [ ${#PROBLEMS[@]} -gt 0 ]; then
  echo "CLOCK PROBLEMS ($GATE_TXT):"
  printf '  %s\n' "${PROBLEMS[@]}"
fi
if [ ${#FAILED[@]} -gt 0 ] || [ ${#PROBLEMS[@]} -gt 0 ]; then
  echo "SESSION $SESSION has problems: see above and $LOG"
else
  echo "SESSION $SESSION COMPLETE"
fi
"$PYTHON" - "$OUT/efficiency.csv" "$SESSION" <<'EOF'
import csv, json, sys
from pathlib import Path
try:
    rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["session"] == sys.argv[2]]
except FileNotFoundError:
    rows = []

def gpu_clock(r):  # loaded GPU MHz of this run, from its JSON record (runs/<tag>.json, tag = raw file stem)
    try:
        c = json.loads((Path(sys.argv[1]).parent / "runs" / (Path(r["raw_file"]).stem + ".json")).read_text())
        g = c["clocks"]["inference"]["gpu_mhz_median"]
        return f"{g:.0f}" if g is not None else "?"
    except Exception:
        return "?"

print(f"{'model':44s} {'prec':5s} {'type':6s} {'try':>3s} {'P50 ms':>8s} {'P99 ms':>8s} {'mJ/frame':>9s} {'net mW':>8s} {'GPU MHz':>7s} warn")
for r in rows:
    print(f"{r['model']:44s} {r.get('precision', ''):5s} {r['run_type']:6s} {r['attempt']:>3s} "
          f"{float(r['lat_p50_ms']):8.2f} {float(r['lat_p99_ms']):8.2f} "
          f"{float(r['energy_mj']):9.2f} {float(r['net_mw']):8.0f} {gpu_clock(r):>7s} {'YES' if r.get('telemetry_warnings') else ''}")
EOF
echo "Next: exit lpcv, then: bash ~/project/scripts/board/host_check.sh after $SESSION"
[ ${#FAILED[@]} -eq 0 ] && [ ${#PROBLEMS[@]} -eq 0 ]
