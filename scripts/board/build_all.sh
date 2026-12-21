#!/usr/bin/env bash
# Build a TensorRT engine for every ONNX file given (or every models/onnx/*.onnx) that has none yet.
# Inside lpcv, with the board to yourself (a build loads the GPU and would disturb someone's
# measurement). Existing engines are reused, never rebuilt silently. No calibration on the board:
#   *_qdq*.onnx (Q/DQ, made on the laptop)  -> engines/<stem>_int8.engine   (explicit quantization, FP16+INT8 flags)
#   any other .onnx (floating point)        -> engines/<stem>_fp16.engine
# Each engine gets .build.json and .layers.json next to it (copies in results/board/engines/).
#
#   bash scripts/board/build_all.sh                                   # every models/onnx/*.onnx
#   bash scripts/board/build_all.sh models/onnx/yolo26m_vd50s0_576x1024.onnx models/onnx/yolo26m_vd50s0_576x1024_qdq.onnx
#   bash scripts/board/build_all.sh some/folder                       # every *.onnx in that folder
#   TIMING_CACHE= bash scripts/board/build_all.sh ...                 # no timing cache
#   PRECISION=int8-implicit bash ... x.onnx                           # fallback only: calibrate on the board
#     (int8-implicit needs CALIB_LIST, e.g. CALIB_LIST=data/calib_train512.txt, and the train images)
#
# Timing cache: engines/timing.cache by default, shared by all builds (FP16 and INT8 alike; entries are
# keyed by layer configuration), so later builds of the same architecture skip most kernel timing.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PRECISION="${PRECISION:-}"
TIMING_CACHE="${TIMING_CACHE-$ROOT/engines/timing.cache}"
CALIB_LIST="${CALIB_LIST:-}"
mkdir -p "$ROOT/engines" "$ROOT/results/board"
LOG="$ROOT/results/board/build_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
if [ "${SKIP_ENV_CHECKS:-0}" != 1 ]; then
  [ "${LPCV_POWER_MODE:-}" = "15W" ] || { echo "LPCV_POWER_MODE='${LPCV_POWER_MODE:-}' (expected 15W; set SKIP_ENV_CHECKS=1 on standalone Jetson setups)"; exit 1; }
  tail -n 1 /course-power.log | grep -q "GR3D_FREQ 0%" || { echo "GPU not idle (or set SKIP_ENV_CHECKS=1 if /course-power.log is absent)."; exit 1; }
fi

ONNX=()
if [ $# -eq 0 ]; then set -- "$ROOT/models/onnx"; fi
for a in "$@"; do
  if [ -d "$a" ]; then
    for f in $(ls "$a"/*.onnx 2>/dev/null | sort); do ONNX+=("$f"); done
  elif [ -f "$a" ]; then
    ONNX+=("$a")
  else
    echo "!! no such file or folder: $a"
  fi
done
[ ${#ONNX[@]} -gt 0 ] || { echo "no ONNX files to build"; exit 1; }

TC_ARGS=()
[ -n "$TIMING_CACHE" ] && TC_ARGS=(--timing-cache "$TIMING_CACHE")
echo "== $(date -Is) building ${#ONNX[@]} file(s); timing cache: ${TIMING_CACHE:-none}"
FAILED=0
for f in "${ONNX[@]}"; do
  stem="$(basename "$f" .onnx)"
  if [ -n "$PRECISION" ]; then p="$PRECISION"
  elif [[ "$stem" == *_qdq* ]]; then p=int8
  else p=fp16; fi
  EXTRA=()
  [ "$p" = "int8-implicit" ] && [ -n "$CALIB_LIST" ] && EXTRA=(--calib-list "$CALIB_LIST")
  echo "== $(date -Is) $f -> engines/${stem}_${p}.engine"
  python3 "$ROOT/scripts/board/build_engine.py" --onnx "$f" --precision "$p" ${TC_ARGS[@]+"${TC_ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} \
    || { echo "!! build failed: $f"; FAILED=$((FAILED + 1)); }
done
ls -l "$ROOT"/engines/
echo "== $(date -Is) done; ${FAILED} failed. Log: $LOG"
