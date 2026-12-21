"""Build colab_bundle.zip in the project root: the scripts and data that
scripts/colab/run_colab.sh needs on Colab. Rebuild it after changing any of
them. Use --final for the 30-epoch jobs without the historical comparison.

  uv run --no-sync python scripts\\colab\\make_bundle.py
"""
import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = [
    "scripts/common.py",
    "scripts/colab/run_colab.sh",
    "scripts/laptop/download_data.py",
    "scripts/laptop/make_coco_gt.py",
    "scripts/laptop/train.py",
    "scripts/laptop/predict_val.py",
    "scripts/laptop/score.py",
    "scripts/laptop/compare_runs.py",
    "data/visdrone_val_coco.json",   # COCO-format val ground truth, built on the laptop
    "data/weights.sha256",           # the laptop's COCO weights, checked against Colab's download
]
HISTORICAL = [
    # the 2026-11-05 job (tag a100), so the Colab job can compare its l and m reruns with it
    "runs/train/l_vd_e5_s0_a100/args.yaml",
    "runs/train/l_vd_e5_s0_a100/results.csv",
    "runs/train/m_vd_e5_s0_a100/args.yaml",
    "runs/train/m_vd_e5_s0_a100/results.csv",
    "results/laptop/predictions/l_vd_e5_s0_a100_pt.metrics.json",
    "results/laptop/predictions/m_vd_e5_s0_a100_pt.metrics.json",
    "results/colab/env_a100.txt",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="omit November comparison files (set OLD_TAG=TAG)")
    files = FILES if parser.parse_args().final else FILES + HISTORICAL
    for f in files:
        if f.endswith(".sh") and b"\r" in (ROOT / f).read_bytes():
            raise SystemExit(f"{f} has Windows line endings; bash on Colab would fail. Convert it to LF.")
    out = ROOT / "colab_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            # the 5-epoch runs moved to runs/train_e5/ on the laptop; Colab still finds them under runs/train/
            src = ROOT / f.replace("runs/train/", "runs/train_e5/", 1) if "_vd_e5_" in f and f.startswith("runs/") else ROOT / f
            z.write(src, f)
            print(f"  {hashlib.sha256(src.read_bytes()).hexdigest()[:12]}  {f}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(files)} files)")


if __name__ == "__main__":
    main()
