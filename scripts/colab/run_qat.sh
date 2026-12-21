#!/usr/bin/env bash
# GPU VM job (GCP L4 or A100): quantization-aware fine-tuning of yolo26l in the M1-C structure,
# with scripts/laptop/qat.py. Export, the laptop TensorRT check and the board use the laptop afterwards.
# It never shuts the VM down: copy the zip off first, then stop the VM yourself.
#
# On the laptop:  uv run --no-sync python scripts/laptop/qat_bundle.py            # -> qat_bundle.zip
#                 gcloud compute scp qat_bundle.zip <vm>:/home/harsha/ --zone <zone>
# On the VM:      mkdir -p ~/qat && python -m zipfile -e ~/qat_bundle.zip ~/qat    (no unzip on the GCP image)
#                 cd ~/qat && nohup setsid bash scripts/colab/run_qat.sh > ~/qat_job.log 2>&1 &
#                 PILOT=1 ... first: 1 epoch on 10% of train, seed 0 only (about 15 min), to check speed and memory
#
# Environment (defaults in brackets)
#   SIZE [l]  SEEDS ["0 1"]  EPOCHS [5]  LR0 [1e-5]  BATCH [4]  WORKERS [8]  NBS [64]  AMP [1]  TAG [gpu name]
#   SIM [graph]  graph: simulate every Q/DQ of the M1-C graph; conv: Conv only; none: FP fine-tune (control)
#   DATASET   an existing VisDrone folder to link (e.g. /home/harsha/project/datasets/VisDrone); else downloaded
#   OUT [/home/harsha/qat_out]   run folders and the result zip
#   PILOT [0] 1: EPOCHS=1, FRACTION=0.1, SEEDS=0, name suffix _pilot
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
SIZE="${SIZE:-l}"; SEEDS="${SEEDS:-0 1}"; EPOCHS="${EPOCHS:-5}"; LR0="${LR0:-1e-5}"; BATCH="${BATCH:-4}"
WORKERS="${WORKERS:-8}"; NBS="${NBS:-64}"; AMP="${AMP:-1}"; FRACTION="${FRACTION:-1.0}"; PILOT="${PILOT:-0}"
SIM="${SIM:-graph}"
OUT="${OUT:-$HOME/qat_out}"
if [ "$PILOT" = 1 ]; then EPOCHS=1; FRACTION=0.1; SEEDS=0; fi

command -v nvidia-smi >/dev/null || { echo "ERROR: no GPU on this machine" >&2; exit 1; }
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
TAG="${TAG:-$(echo "$GPU" | grep -oiE 'A100|H100|L4|T4|A10G' | head -n1 | tr 'A-Z' 'a-z')}"; TAG="${TAG:-gpu}"
JOB="${SIZE}_qat$([ "$SIM" = graph ] || echo "-$SIM")_e${EPOCHS}_lr${LR0}_${TAG}$([ "$PILOT" = 1 ] && echo _pilot || true)"
echo "GPU: $GPU   job: $JOB   seeds: $SEEDS   batch: $BATCH (nbs $NBS)   amp: $AMP   sim: $SIM   fraction: $FRACTION"
mkdir -p "$OUT/runs" results/colab
ENV_TXT="results/colab/env_${JOB}.txt"

# --- environment: same Ultralytics and ModelOpt as the laptop -----------------------------------------------------
pip install -q ultralytics==8.4.14 pycocotools "nvidia-modelopt[torch]==0.48.0"
python - <<'EOF' | tee "$ENV_TXT"
import platform, time, torch, ultralytics, modelopt
import modelopt.torch.quantization  # noqa: F401  (fails here, not after the data download)
print("recorded", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
print("python", platform.python_version(), "torch", torch.__version__, "cuda", torch.version.cuda,
      "gpu", torch.cuda.get_device_name(0), "ultralytics", ultralytics.__version__, "modelopt", modelopt.__version__)
EOF

# --- data: train images for the fine-tune, test-dev labels for the per-epoch selection subset ----------------------
if [ -n "${DATASET:-}" ] && [ ! -e datasets/VisDrone ]; then mkdir -p datasets && ln -s "$DATASET" datasets/VisDrone; fi
[ -d datasets/VisDrone/labels/train ] && [ -d datasets/VisDrone/labels/test ] || python scripts/laptop/download_data.py
# the list may have CRLF endings (git autocrlf on Windows); `|| true` keeps pipefail from ending the job silently
n_sel=$(tr -d '\r' < data/testdev_sel548.txt | while read -r f; do [ -f "$f" ] && echo x || true; done | wc -l)
[ "$n_sel" = 548 ] || { echo "ERROR: $n_sel of the 548 selection images found under datasets/VisDrone/images/test" >&2; exit 1; }

# --- train each seed: start = the 30-epoch checkpoint of that seed, reference = its M1-C Q/DQ scales --------------
ZIP="$OUT/qat_results_${JOB}.zip"
NAMES=()
for s in $SEEDS; do
  name="${JOB}_s${s}"
  w="runs/train/${SIZE}_vd_e30_s${s}_l4/weights/last.pt"
  ref="models/onnx/yolo26${SIZE}_vd30s${s}_576x1024_qdq-cls.amax.json"
  [ -f "$w" ] && [ -f "$ref" ] || { echo "ERROR: missing $w or $ref (rebuild the bundle)" >&2; exit 1; }
  if [ -f "$OUT/runs/$name/qat_record.json" ]; then
    echo "== $name: done already"
  else
    rm -rf "$OUT/runs/$name"                   # no resume: a cut-off run starts again (5 epochs)
    echo "== $name: QAT from $w"
    python scripts/laptop/qat.py train --weights "$w" --ref "$ref" --epochs "$EPOCHS" --lr0 "$LR0" --seed "$s" \
      --batch "$BATCH" --workers "$WORKERS" --nbs "$NBS" --fraction "$FRACTION" --sim "$SIM" --no-val \
      $([ "$AMP" = 1 ] && echo --amp || echo --no-amp) --project "$OUT/runs" --name "$name"
  fi
  NAMES+=("$name")
  # zip after every seed, in the laptop's layout (runs/qat/<name>/...), without best.pt
  python - "$ZIP" "$OUT/runs" "$ENV_TXT" "${NAMES[@]}" <<'EOF'
import os, sys, zipfile
from pathlib import Path
zp, runs, env, names = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
with zipfile.ZipFile(zp + ".part", "w", zipfile.ZIP_DEFLATED) as z:
    for n in names:
        for p in sorted((runs / n).rglob("*")):
            if p.is_file() and p.name != "best.pt":
                z.write(p, f"runs/qat/{n}/{p.relative_to(runs / n).as_posix()}")
        y = runs / f"{n}.data.yaml"
        if y.exists():
            z.write(y, f"runs/qat/{n}.data.yaml")
    z.write(env, env)
os.replace(zp + ".part", zp)
print(f"== zip now holds {len(names)} run(s): {zp}")
EOF
done
echo
for n in "${NAMES[@]}"; do
  echo "$n: $(tail -n 1 "$OUT/runs/$n/results.csv" 2>/dev/null)"
done
echo "DONE: $ZIP ($(du -h "$ZIP" | cut -f1)). Copy it to the laptop BEFORE stopping the VM:"
echo "  gcloud compute scp <vm>:$ZIP . --zone <zone>   (then unzip into the project root)"
