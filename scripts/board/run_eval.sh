#!/usr/bin/env bash
# Accuracy pass on the Jetson, inside lpcv, AFTER the timed sessions (it loads the GPU, so it must never
# overlap a timed run). Not timed: eval_trt.py over the 548 val images for every engine, score threshold 0.001.
#
#   bash scripts/board/run_eval.sh --session M2E                      # every *_vd*_fp16 / *_int8 engine, seeds 0 and 1
#   bash scripts/board/run_eval.sh --session M2E engines/a.engine ... # selected engines
#   bash scripts/board/run_eval.sh --list
# Writes results/board/predictions/<engine stem>.json (+ .meta.json: engine sha256, session, board, precision),
# log results/board/eval_<session>.log. An engine whose prediction file already has a meta with the same engine
# sha256 is skipped (resume after a crash); --force redoes it. Options: --images DIR (default val_images).
# Environment: SKIP_ENV_CHECKS=1 (laptop plumbing test only), PYTHON (default python3), EVAL.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
EVAL="${EVAL:-$ROOT/scripts/board/eval_trt.py}"
SKIP="${SKIP_ENV_CHECKS:-0}"
SESSION="${SESSION:-E$(date +%Y%m%d-%H%M%S)}"
IMAGES="$ROOT/val_images"; FORCE=0; LISTONLY=0
ENGINES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --session) SESSION="$2"; shift 2;;
    --images) IMAGES="$2"; shift 2;;
    --force) FORCE=1; shift;;
    --list) LISTONLY=1; shift;;
    -h|--help) sed -n 2,13p "$0"; exit 0;;
    -*) echo "unknown option $1"; exit 2;;
    *) ENGINES+=("$1"); shift;;
  esac
done
if [ ${#ENGINES[@]} -eq 0 ]; then
  while IFS= read -r f; do ENGINES+=("$f"); done < <(
    ls "$ROOT"/engines/*_vd*_fp16.engine "$ROOT"/engines/*_vd*_int8.engine 2>/dev/null | sort)
fi
[ ${#ENGINES[@]} -gt 0 ] || { echo "no engines: run scripts/board/build_all.sh first"; exit 1; }
echo "accuracy pass $SESSION: ${#ENGINES[@]} engines, about $(( ${#ENGINES[@]} * 90 / 60 + 1 )) min (not timed)"
printf '  %s\n' "${ENGINES[@]}"
[ "$LISTONLY" = 1 ] && exit 0

OUT="$ROOT/results/board"
mkdir -p "$OUT/predictions"
exec > >(tee -a "$OUT/eval_${SESSION}.log") 2>&1
echo "== accuracy pass $SESSION  $(date -Is)  board=$(cat "$ROOT/.board" 2>/dev/null)"
if [ "$SKIP" != 1 ]; then
  [ "${LPCV_POWER_MODE:-}" = "15W" ] || { echo "LPCV_POWER_MODE='${LPCV_POWER_MODE:-}' (expected 15W): are you inside lpcv?"; exit 1; }
  tail -n 1 /course-power.log | grep -q "GR3D_FREQ 0%" || { echo "GPU not idle (or set SKIP_ENV_CHECKS=1 if /course-power.log is absent)."; exit 1; }
fi
n_img=$(ls "$IMAGES" 2>/dev/null | wc -l)
[ "$n_img" -eq 548 ] || { echo "$IMAGES holds $n_img files, expected 548 (unpack and verify the bundle)"; exit 1; }

FAILED=(); DONE=0
for e in "${ENGINES[@]}"; do
  stem="$(basename "$e" .engine)"
  pred="$OUT/predictions/$stem.json"; meta="$OUT/predictions/$stem.meta.json"
  sha="$(sha256sum "$e" | cut -d' ' -f1)"
  if [ "$FORCE" = 0 ] && [ -f "$pred" ] && [ -f "$meta" ] && grep -q "$sha" "$meta"; then
    echo "-- $stem: already done for this engine file, skipping (--force to redo)"; continue
  fi
  echo "== $(date -Is) $stem"
  if "$PYTHON" "$EVAL" --engine "$e" --images "$IMAGES" --session "$SESSION" --board "$(cat "$ROOT/.board" 2>/dev/null)"; then
    DONE=$((DONE+1))
  else
    echo "!! eval failed: $e"; FAILED+=("$e")
  fi
done
echo
ls -l "$OUT/predictions/"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}"; echo "ACCURACY PASS $SESSION has problems"; exit 1
fi
echo "ACCURACY PASS $SESSION COMPLETE ($DONE evaluated)"
