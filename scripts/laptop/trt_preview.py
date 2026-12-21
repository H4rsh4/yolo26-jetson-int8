"""Laptop TensorRT preview: build engines on the laptop GPU with the board's own scripts, run the board's
accuracy pass (eval_trt.py) on all 548 val images, and score them. A preview only: laptop engines run other
kernels than the Jetson's, and their latency is not reportable; the accuracy of an INT8 engine is close to the
board's, because the Q/DQ scales fix the quantization. It also tests build_engine.py and eval_trt.py end to end
before board time.

  uv run --no-sync python scripts/laptop/trt_preview.py models/onnx/yolo26l_vd5s0_576x1024.onnx models/onnx/yolo26l_vd5s0_576x1024_qdq.onnx

Everything goes under models/onnx/test/laptop_trt/ (engines, build records, timing cache, predictions, scores),
never into results/board/. Existing engines and predictions are reused.
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models" / "onnx" / "test" / "laptop_trt"
PY = sys.executable


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", nargs="+")
    ap.add_argument("--images", default=str(ROOT / "datasets" / "VisDrone" / "images" / "val"))
    ap.add_argument("--timing-cache", default=None,
                    help="default <out>/engines/timing.cache; give another file when a second build runs at the same time")
    args = ap.parse_args()

    eng_dir, pred_dir = OUT / "engines", OUT / "predictions"
    eng_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    scores = OUT / "accuracy_laptop_trt.csv"
    for onnx in map(Path, args.onnx):
        prec = "int8" if "_qdq" in onnx.stem else "fp16"
        engine = eng_dir / f"{onnx.stem}_{prec}.engine"
        if not engine.exists():
            run([PY, "scripts/board/build_engine.py", "--onnx", onnx, "--out", engine,
                 "--timing-cache", args.timing_cache or eng_dir / "timing.cache", "--records-dir", eng_dir / "records"])
        pred = pred_dir / f"{engine.stem}.json"
        if not pred.exists():
            run([PY, "scripts/board/eval_trt.py", "--engine", engine, "--images", args.images, "--out", pred,
                 "--session", "laptop-preview", "--board", "laptop-rtx4060"])
        if not pred.with_suffix(".metrics.json").exists():
            run([PY, "scripts/laptop/score.py", pred, "--label", f"laptop TensorRT {engine.stem}", "--csv", scores])

    rows = list(csv.DictReader(open(scores, newline=""))) if scores.exists() else []
    print(f"\n{'engine':52} {'mAP50-95':>8} {'mAP50':>6} {'AP_S':>6}")
    for r in rows:
        print(f"{Path(r['pred']).stem:52} {float(r['map50_95']):8.2f} {float(r['map50']):6.2f} {float(r['ap_small']):6.2f}")


if __name__ == "__main__":
    main()
