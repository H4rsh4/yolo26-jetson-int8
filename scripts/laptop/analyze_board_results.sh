#!/usr/bin/env bash
# Analyze the returned board results. New tables, figures and TeX go to results/reanalysis.
# BOOT=0 reuses existing bootstrap summaries.
set -euo pipefail
cd "$(dirname "$0")/../.." || exit 2
out="${OUT_DIR:-results/reanalysis}"
mkdir -p "$out/numbers" "$out/figures" results/logs
PY() {
  if [ -f .venv/Scripts/python.exe ]; then .venv/Scripts/python.exe -X utf8 "$@"
  else uv run --no-sync python "$@"; fi
}
log() { echo "[$(date +%T)] $*"; }
if [ -n "${INCOMING:-}" ]; then
  PY scripts/laptop/merge_board_results.py "$INCOMING" | tee "$out/merge.log"
  grep -q ', 0 conflicts' "$out/merge.log" || { log "Resolve incoming conflicts first"; exit 2; }
fi
for f in results/board/efficiency.csv data/visdrone_val_coco.json data/visdrone_testdev_holdout1062_coco.json; do
  [ -s "$f" ] || { log "Missing $f. See REPRODUCE.md for the offline PDF build."; exit 2; }
done
PY scripts/laptop/check_r612_int8.py results/board/engines > "$out/precision.log"
PY scripts/laptop/final_diagnostics.py --out "$out/final_diagnostics.csv"
summary=(scripts/laptop/summarize_final.py --diagnostics "$out/final_diagnostics.csv"
         --out-md "$out/final_table.md" --out-tex "$out/numbers/numbers_final.tex" --fig-dir "$out/figures")
log "score predictions"
PY "${summary[@]}" --no-figures > "$out/summary.log"
if [ "${BOOT:-1}" = 1 ]; then
  mkdir -p results/bootstrap
  pids=()
  wait_batch() {
    local pid failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    pids=()
    [ "$failed" = 0 ] || { log "Bootstrap failed. See results/logs/bootstrap_*.log"; exit 2; }
  }
  f() { echo "$1/yolo26$2_vd30s0$3_r612_576x1024$4.json $1/yolo26$2_vd30s1$3_r612_576x1024$4.json"; }
  run() {  # name dir gt A B
    local name=$1 dir=$2 gt=$3; shift 3
    [ "${SKIP_DONE:-0}" = 1 ] && [ -f results/bootstrap/$name.json ] && { log "skip $name: already done"; return 0; }
    local a b; read -r -a a <<< "$1"; read -r -a b <<< "$2"
    for x in "${a[@]}" "${b[@]}"; do [ -f "$x" ] || { log "missing $x"; return 1; }; done
    PY scripts/laptop/bootstrap_ap.py --a "${a[@]}" --b "${b[@]}" --gt "$gt" --reps 2000 --seed 0 --check \
      --json results/bootstrap/$name.json > results/logs/bootstrap_$name.log 2>&1
    log "$name: $(head -n 1 results/logs/bootstrap_$name.log)"
  }
  for set in val td; do
    if [ $set = val ]; then D=results/board/predictions; G=data/visdrone_val_coco.json; P=""; else D=results/board/predictions_testdev; G=data/visdrone_testdev_holdout1062_coco.json; P="td-"; fi
    run ${P}lqat-b        $D $G "$(f $D l _qat _qdq-cls_int8)" "$(f $D m '' _fp16)" & pids+=("$!")
    run ${P}lqat-mft      $D $G "$(f $D l _qat _qdq-cls_int8)" "$(f $D m _ft _fp16)" & pids+=("$!")
    run ${P}lint8cls-b    $D $G "$(f $D l '' _qdq-cls_int8)"   "$(f $D m '' _fp16)" & pids+=("$!")
    wait_batch
    run ${P}lc19-b        $D $G "$(f $D l '' _qdq-c19_int8)"   "$(f $D m '' _fp16)" & pids+=("$!")
    run ${P}lqat-lint8cls $D $G "$(f $D l _qat _qdq-cls_int8)" "$(f $D l '' _qdq-cls_int8)" & pids+=("$!")
    run ${P}lft-mft       $D $G "$(f $D l _ft _fp16)"          "$(f $D m _ft _fp16)" & pids+=("$!")
    wait_batch
    run ${P}lqat-lft      $D $G "$(f $D l _qat _qdq-cls_int8)" "$(f $D l _ft _fp16)" & pids+=("$!")
    run ${P}mqat-b        $D $G "$(f $D m _qat _qdq-cls_int8)" "$(f $D m '' _fp16)" & pids+=("$!")
    wait_batch
  done
fi
log "sel keys, summary, figures"
PY scripts/laptop/sel_keys.py --out "$out/numbers/numbers_sel.tex" > "$out/selection.log"
PY "${summary[@]}" --no-score > "$out/summary.log"
grep -E "^wrote" "$out/summary.log"
PY scripts/laptop/make_pipeline_fig.py --out-dir "$out/figures"
log "post done"
