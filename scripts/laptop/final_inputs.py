"""Prepare test-dev subsets and stage the final fine-tuned models from a clean project root."""
import argparse
import filecmp
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "datasets/VisDrone/images"
ONNX = ROOT / "models/onnx"


def run(script, *args):
    subprocess.run([sys.executable, ROOT / "scripts/laptop" / script, *args], cwd=ROOT, check=True)


def split():
    """Check the partition against the original files before making any changes."""
    lines = (ROOT / "data/testdev_sel548.txt").read_text().splitlines()
    selected = {Path(line).name for line in lines}
    images = {p.name for p in (IMAGES / "test").glob("*.jpg")}
    if len(lines) != 548 or len(selected) != 548 or len(images) != 1610 or not selected <= images:
        raise SystemExit("Expected 548 distinct manifest entries drawn from 1,610 test-dev JPEGs")
    if len(list((IMAGES / "val").glob("*.jpg"))) != 548:
        raise SystemExit("Expected 548 validation images")
    for subset in ("test", "val"):
        if not (IMAGES.parent / "labels" / subset).is_dir():
            raise SystemExit(f"Missing labels for {subset}")
    parts = [("testdev_sel548", selected, "sel548"), ("testdev_holdout", images - selected, "holdout1062")]
    for folder, names, _ in parts:
        dest = IMAGES / folder
        if dest.exists() and any(p.name not in names for p in dest.iterdir()):
            raise SystemExit(f"Unexpected files in {dest}")
        for name in sorted(names):
            source, target = IMAGES / "test" / name, dest / name
            if target.exists() and not filecmp.cmp(source, target, shallow=False):
                raise SystemExit(f"Different file already present: {target}")
    run("make_coco_gt.py")
    for folder, names, suffix in parts:
        dest = IMAGES / folder
        dest.mkdir(exist_ok=True)
        for name in sorted(names):
            if not (dest / name).exists():
                shutil.copyfile(IMAGES / "test" / name, dest / name)
        run("make_coco_gt.py", "--images", dest, "--labels", IMAGES.parent / "labels/test",
            "--out", ROOT / f"data/visdrone_testdev_{suffix}_coco.json")


def export(list_only):
    """Use the exact names read by sel_keys.py and by the board build scripts."""
    scores = []
    staged = []
    for size in "lm":
        for seed in (0, 1):
            base = f"yolo26{size}_vd30s{seed}"
            ref = ONNX / f"{base}_576x1024_qdq-cls.onnx"
            for tag, variant in (("qat", ""), ("ft", "-none")):
                job = f"{size}_qat{variant}_e5_lr1e-5_l4_s{seed}"
                weights = ROOT / f"runs/qat/{job}/weights/last.pt"
                for path in (ref, weights):
                    if not path.is_file():
                        raise SystemExit(f"Missing input: {path}")
                if not list_only:
                    run("qat.py", "export", "--weights", weights, "--ref", ref, "--name", base + tag)
                stem = ONNX / "test/qat" / f"{base}{tag}_576x1024"
                qdq = stem.with_name(stem.name + "_qdq-cls")
                scores.append(qdq.with_suffix(".onnx"))
                if tag == "ft":
                    scores.append(stem.with_suffix(".onnx"))
                for ext in ((".onnx", ".json") if tag == "qat" else (".onnx",)):
                    source = (qdq if tag == "qat" else stem).with_suffix(ext)
                    target = ONNX / source.name.replace(base + tag, base + "_" + tag)
                    print(f"{job} -> {target.name}")
                    staged.append((source, target))
    if not list_only:
        for source, target in staged:
            if target.exists() and not filecmp.cmp(source, target, shallow=False):
                raise SystemExit(f"Refusing to replace {target}. Use a clean working copy.")
            if not target.exists():
                shutil.copyfile(source, target)
        run("qat.py", "eval", *scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("split", help="create the two test-dev folders and all three COCO ground truths")
    sub.add_parser("export", help="export, stage and score the 8 trained checkpoints").add_argument(
        "--list", action="store_true", help="check inputs and list destinations without exporting")
    args = parser.parse_args()
    if args.step == "split":
        split()
    else:
        export(args.list)
