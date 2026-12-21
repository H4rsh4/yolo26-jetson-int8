#!/usr/bin/env bash
# Colab job: fine-tune YOLO26 on VisDrone2019-DET at 1024 with the original recipe (the settings of
# l_vd_e5_s0_a100 and m_vd_e5_s0_a100), predict val with the fixed 1024x576 letterbox, score with pycocotools,
# compare with an earlier job, and zip what the laptop needs: last.pt, predictions, scores, epoch times,
# environment, comparison.
#
# Colab cell, A100 runtime, after uploading colab_bundle.zip to /content:
#   !unzip -q -o /content/colab_bundle.zip -d /content/project && bash /content/project/scripts/colab/run_colab.sh
# Another job, e.g. the 50-epoch fine-tunes:
#   !SIZES="l m" EPOCHS=50 SEEDS="0 1" TAG=a100 bash /content/project/scripts/colab/run_colab.sh
#
# Environment (defaults: all four sizes, 5 epochs, seed 0, i.e. the whole first-round table from one job)
#   SIZES "n s m l"  EPOCHS 5  SEEDS "0"  BATCH 8  WORKERS 8
#   TAG a100b     run names <size>_vd_e<EPOCHS>_s<seed>_<TAG>. Tag a100 is the 2026-11-05 job (l and m), so the
#                 reruns get new names and the earlier runs stay on the laptop to compare with.
#   OLD_TAG a100  the job to compare with (scripts/laptop/compare_runs.py); its l and m records are in the bundle.
#   A TAG starting with "a100" refuses any other GPU, so epoch times and run names never mix GPUs.
# Google Drive mounted at /content/drive: run folders and the zip go to MyDrive/yolo26_visdrone, and a run cut off by a
# disconnect resumes from its last finished epoch when the same cell is run again, in a new VM too.
# The zip is rebuilt after every model, always in the project layout (runs/train/<name>/...), and only adds files
# on the laptop. Output: <OUT>/colab_results_<TAG>_e<EPOCHS>_<sizes>.zip; unzip it into the project root.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
SIZES="${SIZES:-n s m l}"; EPOCHS="${EPOCHS:-5}"; SEEDS="${SEEDS:-0}"
BATCH="${BATCH:-8}"; WORKERS="${WORKERS:-8}"; TAG="${TAG:-a100b}"; OLD_TAG="${OLD_TAG:-a100}"
DRIVE="${DRIVE:-/content/drive/MyDrive}"
JOB="${TAG}_e${EPOCHS}_$(echo "$SIZES" | tr -d ' ')"
if [ "$SEEDS" != "0" ]; then JOB="${JOB}_s$(echo "$SEEDS" | tr -d ' ')"; fi

# --- GPU -------------------------------------------------------------------------------------------------------
command -v nvidia-smi >/dev/null || { echo "ERROR: no GPU in this runtime (Runtime > Change runtime type)" >&2; exit 1; }
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
echo "GPU: $GPU   job: $JOB   sizes: $SIZES   epochs: $EPOCHS   seeds: $SEEDS   batch: $BATCH"
if [[ "$TAG" == a100* ]] && [[ "$GPU" != *A100* ]]; then
  echo "ERROR: this runtime has '$GPU', not an A100. Pick A100 under Runtime > Change runtime type, or run" >&2
  echo "with a TAG naming this GPU, so these runs are not mixed up with the A100 ones." >&2
  exit 1
fi

# --- where results live ----------------------------------------------------------------------------------------
ON_DRIVE=0
if [ -d "$DRIVE" ]; then
  ON_DRIVE=1
  OUT="${OUT:-$DRIVE/yolo26_visdrone}"
  RUNS="$OUT/runs/train"                       # Ultralytics writes here directly; resume finds it in a new VM
  echo "Drive mounted: checkpoints in $RUNS"
elif [ "${ALLOW_NO_DRIVE:-0}" = 1 ]; then
  OUT="${OUT:-/content}"
  RUNS="$ROOT/runs/train"
  echo "Drive not mounted (ALLOW_NO_DRIVE=1): everything stays in this VM. Download the zip before the runtime ends."
else
  # Without Drive, checkpoints and the zip live only in the VM and vanish with it, so refuse to start.
  echo "ERROR: Google Drive is not mounted at $DRIVE. Run first, in a Python cell:" >&2
  echo "  from google.colab import drive; drive.mount('/content/drive')" >&2
  echo "(or set ALLOW_NO_DRIVE=1 to keep everything in this VM, at your own risk)" >&2
  exit 1
fi
mkdir -p "$OUT" "$RUNS" results/colab
ZIP="$OUT/colab_results_${JOB}.zip"
ENV_TXT="results/colab/env_${JOB}.txt"
CSV="results/colab/accuracy_${JOB}.csv"
SUMMARY="results/colab/summary_${JOB}.txt"
COMPARE="results/colab/compare_${OLD_TAG}_vs_${TAG}_e${EPOCHS}.md"
rm -f "$CSV" "$SUMMARY" "$COMPARE"             # every run of this cell re-scores every model of the job

# --- environment, data, checks ---------------------------------------------------------------------------------
pip install -q ultralytics==8.4.14 pycocotools
python - <<'EOF' | tee "$ENV_TXT"
import platform, time, torch, ultralytics
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
print("recorded", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
print("python", platform.python_version(), "torch", torch.__version__, "cuda", torch.version.cuda,
      "gpu", gpu, "ultralytics", ultralytics.__version__)
EOF
for f in results/colab/env_"${OLD_TAG}".txt; do
  if [ -f "$f" ]; then echo "earlier job ($OLD_TAG): $(grep '^python ' "$f")"; fi
done
[ -d datasets/VisDrone/labels/val ] || python scripts/laptop/download_data.py
python - <<'EOF' | tee -a "$ENV_TXT"
# The val labels must be the ones data/visdrone_val_coco.json was built from, and the COCO weights should be
# the ones the board's ONNX files came from.
import hashlib, json
from pathlib import Path
n = sum(1 for f in Path("datasets/VisDrone/labels/val").glob("*.txt") for ln in f.read_text().splitlines() if ln.strip())
gt = len(json.loads(Path("data/visdrone_val_coco.json").read_text())["annotations"])
print(f"val boxes: labels {n}, COCO ground truth {gt}")
if n != gt:
    raise SystemExit("ERROR: the val labels differ from data/visdrone_val_coco.json, so scores would not be comparable")
for line in Path("data/weights.sha256").read_text().splitlines():
    if line.strip():
        want, p = line.split()
        got = hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else "missing"
        print(f"{p}: " + ("same as the laptop copy" if got == want else f"DIFFERENT from the laptop copy ({got})"))
EOF

# --- zip: summary of the finished models, rebuilt after each one -----------------------------------------------
pack() {
python - "$ZIP" "$RUNS" "$SUMMARY" "$ENV_TXT" "$CSV" "$COMPARE" "$@" <<'EOF'
import csv, json, os, sys, zipfile
from pathlib import Path
zp, runs, summ, *extra = sys.argv[1:7]        # extra: env, accuracy CSV, comparison (if written yet)
names = sys.argv[7:]
lines, files = [], []                          # files: (path, name in the zip = path in the project)
for n in names:
    run = Path(runs, n)
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(run / "results.csv"))]
    m = json.loads(Path(f"results/laptop/predictions/{n}_pt.metrics.json").read_text())
    lines.append(f"{n}: {len(rows)} epochs, {float(rows[-1]['time']) / len(rows) / 60:.1f} min/epoch, "
                 f"mAP50-95 {m['map50_95']:.1f}, AP_small {m['ap_small']:.1f}")
    files += [(p, f"runs/train/{n}/{p.relative_to(run).as_posix()}")
              for p in sorted(run.rglob("*")) if p.is_file() and p.name != "best.pt"]
    files += [(p, p.as_posix()) for p in sorted(Path("results/laptop/predictions").glob(f"{n}_pt.*"))]
Path(summ).write_text("\n".join(lines) + "\n")
files += [(Path(p), p) for p in [summ, *extra] if Path(p).exists()]
with zipfile.ZipFile(zp + ".part", "w", zipfile.ZIP_DEFLATED) as z:
    for p, arc in files:
        z.write(p, arc)
os.replace(zp + ".part", zp)                   # never leave a half-written zip behind
print(f"== zip now holds {len(names)} model(s): {zp}")
EOF
}

# --- train, predict, score -------------------------------------------------------------------------------------
NAMES=()
for seed in $SEEDS; do
  for s in $SIZES; do
    name="${s}_vd_e${EPOCHS}_s${seed}_${TAG}"
    run="$RUNS/$name"
    done_ep=0
    if [ -f "$run/results.csv" ]; then done_ep=$(( $(wc -l < "$run/results.csv") - 1 )); fi
    if [ -f "$run/weights/last.pt" ] && [ "$done_ep" -ge "$EPOCHS" ]; then
      echo "== $name: already trained ($done_ep epochs)"
    elif [ -f "$run/weights/last.pt" ]; then
      echo "== $name: resuming after epoch $done_ep of $EPOCHS"
      python scripts/laptop/train.py --size "$s" --resume --name "$name" --project "$RUNS" \
        --batch "$BATCH" --workers "$WORKERS"
    else
      rm -rf "$run"                            # died before its first checkpoint; else Ultralytics makes <name>2
      echo "== $name: training"
      python scripts/laptop/train.py --size "$s" --epochs "$EPOCHS" --batch "$BATCH" --workers "$WORKERS" \
        --seed "$seed" --name "$name" --project "$RUNS"
    fi
    # last.pt, not best.pt: best.pt is picked on the same val set that is reported
    python scripts/laptop/predict_val.py --weights "$run/weights/last.pt" --name "${name}_pt"
    python scripts/laptop/score.py "results/laptop/predictions/${name}_pt.json" \
      --label "yolo26$s, $EPOCHS ep, seed $seed, $TAG batch $BATCH, PyTorch" --csv "$CSV"
    NAMES+=("$name")
    pack "${NAMES[@]}"
  done
done

# --- comparison with the earlier job, final zip ----------------------------------------------------------------
if [ "$OLD_TAG" != "$TAG" ]; then
  python scripts/laptop/compare_runs.py --old-tag "$OLD_TAG" --new-tag "$TAG" --epochs "$EPOCHS" \
    --seeds $SEEDS --sizes $SIZES --runs "$RUNS" --out "$COMPARE"
  pack "${NAMES[@]}"
fi
echo
cat "$SUMMARY"
echo
echo "DONE: $ZIP ($(du -h "$ZIP" | cut -f1))"
if [ "$ON_DRIVE" = 1 ]; then
  echo "It is on Google Drive, in My Drive/${OUT#"$DRIVE"/}/."
else
  echo "Download it now (Files panel, or a cell: from google.colab import files; files.download('$ZIP'))."
fi
echo "Unzip into the laptop project root. For the final runs see REPRODUCE.md, step 3."
