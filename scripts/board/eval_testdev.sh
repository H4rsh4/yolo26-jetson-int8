#!/usr/bin/env bash
# Accuracy pass on the HELD-OUT VisDrone test-dev images (the 1,062 test-dev images never used for any choice;
# the other 548 are the selection subset), inside lpcv, never during a timed session. Not timed.
#
#   bash scripts/board/eval_testdev.sh --session FT                      # every r612 VisDrone engine
#   bash scripts/board/eval_testdev.sh --session FT engines/a.engine ... # selected engines
#   bash scripts/board/eval_testdev.sh --list
# Images: testdev_holdout/ (from the board bundle; 1,062 files). Writes results/board/predictions_testdev/
# <engine stem>.json (+ .meta.json). An engine whose meta already has the same engine sha256 is skipped
# (resume: run the same command again). Log results/board/eval_testdev_<session>.log.
# Last line: "TESTDEV PASS <id> COMPLETE (<n> evaluated)".
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
SESSION="T$(date +%Y%m%d-%H%M%S)"
IMAGES="$ROOT/testdev_holdout"; EXPECT=1062; LISTONLY=0
ENGINES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --session) SESSION="$2"; shift 2;;
    --list) LISTONLY=1; shift;;
    -h|--help) sed -n 2,11p "$0"; exit 0;;
    -*) echo "unknown option $1"; exit 2;;
    *) ENGINES+=("$1"); shift;;
  esac
done
if [ ${#ENGINES[@]} -eq 0 ]; then
  while IFS= read -r f; do ENGINES+=("$f"); done < <(
    ls "$ROOT"/engines/*_vd*_r612_*_fp16.engine "$ROOT"/engines/*_vd*_r612_*_int8.engine 2>/dev/null | sort)
fi
[ ${#ENGINES[@]} -gt 0 ] || { echo "no r612 engines: run scripts/board/rebuild_r612.sh first"; exit 1; }
echo "test-dev pass $SESSION: ${#ENGINES[@]} engines on $EXPECT held-out images, about $(( ${#ENGINES[@]} * 80 / 60 + 1 )) min (not timed)"
printf '  %s\n' "${ENGINES[@]}"
[ "$LISTONLY" = 1 ] && exit 0

OUT="$ROOT/results/board/predictions_testdev"
mkdir -p "$OUT"
exec > >(tee -a "$ROOT/results/board/eval_testdev_${SESSION}.log") 2>&1
echo "== test-dev pass $SESSION  $(date -Is)  board=$(cat "$ROOT/.board" 2>/dev/null)"
if [ "${SKIP_ENV_CHECKS:-0}" != 1 ]; then
  [ "${LPCV_POWER_MODE:-}" = "15W" ] || { echo "LPCV_POWER_MODE='${LPCV_POWER_MODE:-}' (expected 15W; set SKIP_ENV_CHECKS=1 on standalone Jetson setups)"; exit 1; }
  tail -n 1 /course-power.log | grep -q "GR3D_FREQ 0%" || { echo "GPU not idle (or set SKIP_ENV_CHECKS=1 if /course-power.log is absent)."; exit 1; }
fi
n_img=$(ls "$IMAGES" 2>/dev/null | wc -l)
[ "$n_img" -eq "$EXPECT" ] || { echo "$IMAGES holds $n_img files, expected $EXPECT (unpack and verify the bundle)"; exit 1; }

FAILED=(); DONE=0
for e in "${ENGINES[@]}"; do
  stem="$(basename "$e" .engine)"
  pred="$OUT/$stem.json"; meta="$OUT/$stem.meta.json"
  sha="$(sha256sum "$e" | cut -d' ' -f1)"
  if [ -f "$pred" ] && [ -f "$meta" ] && grep -q "$sha" "$meta"; then
    echo "-- $stem: already done for this engine file, skipping"; continue
  fi
  echo "== $(date -Is) $stem"
  if "$PYTHON" "$ROOT/scripts/board/eval_trt.py" --engine "$e" --images "$IMAGES" --expect-images "$EXPECT" \
       --out "$pred" --session "$SESSION" --board "$(cat "$ROOT/.board" 2>/dev/null)"; then
    DONE=$((DONE+1))
  else
    echo "!! eval failed: $e"; FAILED+=("$e")
  fi
done
echo
ls -l "$OUT/"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}"; echo "TESTDEV PASS $SESSION has problems"; exit 1
fi
echo "TESTDEV PASS $SESSION COMPLETE ($DONE evaluated)"
