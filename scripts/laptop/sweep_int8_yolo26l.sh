#!/usr/bin/env bash
# yolo26l on the test-dev selection subset (548 images), laptop TensorRT: the as-built variants, then the module sweep.
# 1) seed 0 and seed 1: FP16, qdq, and the derived variants as built (no module sweep: --modules with no values)
# 2) seed 0: the full module sweep plus the backbone, neck and head groups and TensorRT's implicit INT8 (cached rows reused)
set -euo pipefail
cd "$(dirname "$0")/../.."
run_python() { uv run --no-sync python "$@"; }
X=(qdq-s8 qdq-cls qdq-cs8 qdq-head)
GROUPS_T3=(backbone=0-10 neck=11-22 'box=re:/model\.23/one2one_cv2\.' 'cls=re:/model\.23/one2one_cv3\.'
           'last=re:one2one_cv[23]\.\d\.2/' 'lastcls=re:one2one_cv3\.\d\.2/' 'lastbox=re:one2one_cv2\.\d\.2/')
for s in 0 1; do
  b=models/onnx/yolo26l_vd30s${s}_576x1024
  echo "=== T3 seed $s $(date -Is)"
  run_python scripts/laptop/int8_sweep.py ${b}_qdq.onnx --modules --extra $(for v in "${X[@]}"; do echo "${b}_${v}.onnx"; done) || { echo "T3 seed $s FAILED"; exit 1; }
  cp results/int8_sweep_yolo26l_vd30s${s}_576x1024.csv results/int8_sweep_yolo26l_vd30s${s}_576x1024_t3.csv
done
echo "=== T5 seed 0 full sweep $(date -Is)"
b=models/onnx/yolo26l_vd30s0_576x1024
run_python scripts/laptop/int8_sweep.py ${b}_qdq.onnx --extra $(for v in "${X[@]}"; do echo "${b}_${v}.onnx"; done) --groups "${GROUPS_T3[@]}" --implicit \
  || { echo "T5 FAILED"; exit 1; }
echo "=== ALL DONE $(date -Is)"
