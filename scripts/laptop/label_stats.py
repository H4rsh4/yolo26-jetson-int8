"""The reason for the input size, computed from the labels before any model is
trained: how many VisDrone val objects shrink below one stride-8 cell (8 px)
at each candidate input. All shapes are 16:9 letterboxes, like the engine,
plus Ultralytics' default 640 x 640 for reference.

  .venv\\Scripts\\python scripts\\laptop\\label_stats.py [--split val]
Writes data/label_stats_<split>.md and .csv.
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, NAMES, letterbox_params  # noqa: E402

SHAPES = [(360, 640), (576, 1024), (720, 1280), (640, 640)]
CELL = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    args = ap.parse_args()
    img_dir = ROOT / "datasets" / "VisDrone" / "images" / args.split
    lab_dir = ROOT / "datasets" / "VisDrone" / "labels" / args.split
    boxes = []                                  # (cls, w_px, h_px, W, H) in original pixels
    sizes = {}
    for f in sorted(img_dir.glob("*.jpg")):
        with Image.open(f) as im:
            W, H = im.size
        sizes[(W, H)] = sizes.get((W, H), 0) + 1
        lf = lab_dir / f"{f.stem}.txt"
        for line in (lf.read_text().split("\n") if lf.exists() else []):
            p = line.split()
            if len(p) >= 5:
                boxes.append((int(p[0]), float(p[3]) * W, float(p[4]) * H, W, H))
    n = len(boxes)
    rows = []
    for (Ht, Wt) in SHAPES:
        hs, mins = [], []
        for c, w, h, W, H in boxes:
            r = letterbox_params(H, W, Ht, Wt)[0]
            hs.append(h * r)
            mins.append(min(w, h) * r)
        small = [i for i, (c, *_rest) in enumerate(boxes) if c in (0, 1)]   # pedestrian, people
        rows.append({
            "input": f"{Wt}x{Ht}", "boxes": n,
            "share_h_lt_8px": sum(v < CELL for v in hs) / n,
            "share_min_side_lt_8px": sum(v < CELL for v in mins) / n,
            "share_h_lt_8px_pedestrian_people": sum(hs[i] < CELL for i in small) / max(1, len(small)),
            "median_h_px": statistics.median(hs),
        })
    coco_small = sum(w * h < 32 ** 2 for _, w, h, _, _ in boxes) / n
    per_class = {NAMES[k]: sum(b[0] == k for b in boxes) for k in range(len(NAMES))}
    out = ROOT / "data" / f"label_stats_{args.split}"
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# VisDrone2019-DET {args.split}: object size after letterboxing",
             "", f"{len(list(img_dir.glob('*.jpg')))} images, {n} boxes (Ultralytics labels: ignored regions dropped).",
             f"Image sizes: " + ", ".join(f"{w}x{h} ({k})" for (w, h), k in sorted(sizes.items(), key=lambda t: -t[1])),
             f"COCO-small (area < 32^2 at original resolution): {100 * coco_small:.1f}% of boxes.",
             "Boxes per class: " + ", ".join(f"{k} {v}" for k, v in per_class.items()),
             "", "| Input (W x H) | Boxes < 8 px tall | Boxes with shorter side < 8 px | Pedestrian+people < 8 px tall | Median height (px) |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['input']} | {100 * r['share_h_lt_8px']:.1f}% | {100 * r['share_min_side_lt_8px']:.1f}% | "
                     f"{100 * r['share_h_lt_8px_pedestrian_people']:.1f}% | {r['median_h_px']:.1f} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
