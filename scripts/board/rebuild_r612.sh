#!/usr/bin/env bash
# Rebuild every VisDrone engine on the board at the 15 W clocks (GPU 612 MHz), with a FRESH timing cache,
# under new names, so the final table's engines all had their kernels chosen at the clock they are timed at.
# Inside lpcv, with the board to yourself. The old engines stay untouched (they are the build-clock control).
#
#   bash scripts/board/rebuild_r612.sh            # build every missing r612 twin
#   bash scripts/board/rebuild_r612.sh --list     # print old engine -> ONNX -> new engine, and exit
#
# For each engines/yolo26<x>_vd<E>s<S>[_qat|_ft]_576x1024[_qdq...]_<fp16|int8>.engine (no _r612 in it):
#   ONNX   models/onnx/<engine stem without _<precision>>.onnx      (the same file the old engine was built from)
#   new    engines/yolo26<x>_vd<E>s<S>[_qat|_ft]_r612_576x1024[_qdq...]_<precision>.engine
# built by build_engine.py with --out (never from a renamed or linked ONNX: build_engine.py resolves links, so
# the default output name would be the OLD engine's) and --timing-cache engines/timing_r612.cache (new file;
# the older cache engines/timing.cache was filled at 1,005 MHz and is not read). An existing new engine is reused
# (resume after a dropped connection: run the same command again).
# Last line: "== <time> done; <n> failed." (as build_all.sh). Log: results/board/build_r612_<time>.log.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CACHE="$ROOT/engines/timing_r612.cache"
GPU_MAX=/sys/class/devfreq/17000000.gpu/max_freq
LISTONLY=0
case "${1:-}" in
  --list) LISTONLY=1;;
  -h|--help) sed -n 2,16p "$0"; exit 0;;
  "") ;;
  *) echo "unknown argument $1"; exit 2;;
esac

OLD=(); ONNX=(); NEW=(); PREC=(); MISSING=()
while IFS= read -r e; do
  stem="$(basename "$e" .engine)"
  [[ "$stem" == *_r612_* ]] && continue
  prec="${stem##*_}"; base="${stem%_*}"
  [[ "$prec" == fp16 || "$prec" == int8 ]] || continue
  [[ "$base" =~ ^(yolo26[nslm]_vd[0-9]+s[0-9]+(_qat|_ft)?)_(576x1024.*)$ ]] || continue
  newstem="${BASH_REMATCH[1]}_r612_${BASH_REMATCH[3]}_${prec}"
  onnx="$ROOT/models/onnx/${base}.onnx"
  if [ ! -f "$onnx" ]; then MISSING+=("$onnx"); continue; fi
  OLD+=("$e"); ONNX+=("$onnx"); NEW+=("$ROOT/engines/${newstem}.engine"); PREC+=("$prec")
done < <(ls "$ROOT"/engines/yolo26*_vd*_fp16.engine "$ROOT"/engines/yolo26*_vd*_int8.engine 2>/dev/null | sort)

N=${#NEW[@]}
todo=0; for n in "${NEW[@]}"; do [ -f "$n" ] || todo=$((todo + 1)); done
echo "r612 rebuild: $N engines ($todo to build, $((N - todo)) already there); timing cache $(basename "$CACHE") ($([ -f "$CACHE" ] && echo "exists, $(stat -c %s "$CACHE") bytes" || echo new))"
for i in "${!NEW[@]}"; do
  printf '  %-48s <- %s%s\n' "$(basename "${NEW[$i]}")" "$(basename "${ONNX[$i]}")" "$([ -f "${NEW[$i]}" ] && echo '   (exists)')"
done
if [ ${#MISSING[@]} -gt 0 ]; then printf '!! no ONNX for an old engine (skipped): %s\n' "${MISSING[@]}"; fi
[ "$N" -gt 0 ] || { echo "no VisDrone engines found in engines/"; exit 1; }
echo "estimated: about 75-100 min with a new cache (the first build of each graph times its kernels; seed-1 and same-graph twins take about 40 s)"
[ "$LISTONLY" = 1 ] && exit 0

mkdir -p "$ROOT/results/board"
LOG="$ROOT/results/board/build_r612_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
if [ "${SKIP_ENV_CHECKS:-0}" != 1 ]; then
  [ "${LPCV_POWER_MODE:-}" = "15W" ] || { echo "LPCV_POWER_MODE='${LPCV_POWER_MODE:-}' (expected 15W; set SKIP_ENV_CHECKS=1 on standalone Jetson setups)"; exit 1; }
  tail -n 1 /course-power.log | grep -q "GR3D_FREQ 0%" || { echo "GPU not idle (or set SKIP_ENV_CHECKS=1 if /course-power.log is absent)."; exit 1; }
fi
if [ -r "$GPU_MAX" ]; then
  gm="$(cat "$GPU_MAX")"
  [ "$gm" = 612000000 ] || { echo "GPU max_freq is $gm, not 612000000: the 15 W cap is not in place; stop and report"; exit 1; }
  echo "GPU max_freq $gm (15 W cap in place)"
else
  echo "note: $GPU_MAX not readable here; the host-side free check covers the cap"
fi

echo "== $(date -Is) r612 rebuild of $N engines ($todo to build); timing cache: $CACHE"
FAILED=0
for i in "${!NEW[@]}"; do
  echo "== $(date -Is) ${ONNX[$i]#$ROOT/} -> engines/$(basename "${NEW[$i]}")"
  python3 "$ROOT/scripts/board/build_engine.py" --onnx "${ONNX[$i]}" --precision "${PREC[$i]}" \
      --out "${NEW[$i]}" --timing-cache "$CACHE" \
    || { echo "!! build failed: ${NEW[$i]}"; FAILED=$((FAILED + 1)); }
done
ls -l "$ROOT"/engines/*_r612_* 2>/dev/null
echo "== $(date -Is) done; ${FAILED} failed. Log: $LOG"
