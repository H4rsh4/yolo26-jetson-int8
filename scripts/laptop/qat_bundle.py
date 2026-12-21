"""Build qat_bundle.zip in the project root: what scripts/colab/run_qat.sh needs on a GPU VM.

  uv run --no-sync python scripts/laptop/qat_bundle.py              # l, seeds 0 and 1 (about 95 MB)
  uv run --no-sync python scripts/laptop/qat_bundle.py --sizes l n  # also the n files, for a cheap pilot

Holds the scripts, the selection list, the starting 30-epoch checkpoints and the reference activation scales
(<M1-C Q/DQ stem>.amax.json from `qat.py amax`), so the VM never needs the 95 MB Q/DQ ONNX files.
Not in it: the dataset (run_qat.sh links DATASET or downloads it).
"""
import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ["scripts/common.py", "scripts/laptop/qat.py", "scripts/laptop/download_data.py", "scripts/laptop/score.py",
           "scripts/colab/run_qat.sh", "scripts/colab/qat_chain.sh",
           "data/testdev_sel548.txt", "data/visdrone_testdev_sel548_coco.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", default=["l"])
    ap.add_argument("--seeds", nargs="+", default=["0", "1"])
    args = ap.parse_args()
    files = list(SCRIPTS)
    for x in args.sizes:
        for s in args.seeds:
            for f in (f"runs/train/{x}_vd_e30_s{s}_l4/weights/last.pt",
                      f"models/onnx/yolo26{x}_vd30s{s}_576x1024_qdq-cls.amax.json"):
                if (ROOT / f).exists():
                    files.append(f)
                else:
                    print(f"note: {f} missing (n: `qat.py amax` on its _qdq-cls file; other seeds may not exist)")
    for f in files:
        if f.endswith(".sh") and b"\r" in (ROOT / f).read_bytes():
            raise SystemExit(f"{f} has Windows line endings; bash on the VM would fail. Convert it to LF.")
    out = ROOT / "qat_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, f)
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {out.name}: {len(files)} files, {out.stat().st_size / 2**20:.1f} MiB, sha256 {h}")
    for f in files:
        print(f"  {f}")


if __name__ == "__main__":
    main()
