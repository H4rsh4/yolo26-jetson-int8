#!/usr/bin/env bash
# yolo26l with the class branch and module 19 in FP16 (M1-C19), scored as built; yolo26m B, B-Q, B-Q-C on the selection subset.
set -euo pipefail
cd "$(dirname "$0")/../.."
run_python() { uv run --no-sync python "$@"; }
for s in 0 1; do
  b=models/onnx/yolo26l_vd30s${s}_576x1024
  echo "=== l c19 seed $s $(date -Is)"
  run_python scripts/laptop/int8_sweep.py ${b}_qdq.onnx --run-name cls19 --modules --extra ${b}_qdq-c19.onnx \
    --groups 'cls19=re:^/model\.19/|^/model\.23/one2one_cv3\.' 'm19=re:^/model\.19/' || { echo "l c19 seed $s FAILED"; exit 1; }
done
for s in 0 1; do
  b=models/onnx/yolo26m_vd30s${s}_576x1024
  echo "=== m seed $s $(date -Is)"
  run_python scripts/laptop/int8_sweep.py ${b}_qdq.onnx --modules --extra ${b}_qdq-cls.onnx || { echo "m seed $s FAILED"; exit 1; }
done
echo "=== ALL DONE $(date -Is)"
