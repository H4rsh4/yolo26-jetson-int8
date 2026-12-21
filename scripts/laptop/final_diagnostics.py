"""Validation error counts (matched, duplicate, wrong-class and unmatched boxes) with one greedy matching rule.

Reads the *rebuilt* board engines' saved predictions. Never changes a prediction or a score.
Run after the validation pass, before summarize_final.py. The CSV is safe to share.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"M0": ("", "fp16"), "M1": ("", "qdq_int8"), "M1-S8": ("", "qdq-s8_int8"),
          "M1-C": ("", "qdq-cls_int8"), "M1-C19": ("", "qdq-c19_int8"), "M1-QAT": ("_qat", "qdq-cls_int8")}
KINDS = ("matched", "duplicate", "wrong_class", "unmatched")


def count_image(detections, labels):
    """COCO xywh boxes. Ties keep the original detection and annotation order."""
    counts = Counter()
    if not labels:
        counts["unmatched"] = len(detections)
        return counts
    boxes = np.asarray([g["bbox"] for g in labels], dtype=float)
    classes = np.asarray([g["category_id"] for g in labels])
    area = boxes[:, 2] * boxes[:, 3]
    used = np.zeros(len(labels), dtype=bool)
    for det in sorted(detections, key=lambda d: -d["score"]):
        x, y, w, h = det["bbox"]
        overlap = (np.minimum(boxes[:, :2] + boxes[:, 2:], [x + w, y + h])
                   - np.maximum(boxes[:, :2], [x, y]))
        inter = np.maximum(overlap, 0).prod(axis=1)
        iou = inter / np.maximum(area + w*h - inter, 1e-12)
        same = (iou >= 0.5) & (classes == det["category_id"])
        free = same & ~used
        if free.any():
            used[np.where(free, iou, -1).argmax()] = True
            counts["matched"] += 1
        elif same.any():
            counts["duplicate"] += 1
        elif (iou >= 0.5).any():
            counts["wrong_class"] += 1
        else:
            counts["unmatched"] += 1
    return counts


def evaluate(path, labels):
    per_image = defaultdict(list)
    for det in json.loads(path.read_text()):
        if det["image_id"] not in labels:
            raise ValueError(f"Unknown image in {path}")
        if det["score"] >= 0.25:
            per_image[det["image_id"]].append(det)
    counts = Counter()
    for stem, detections in per_image.items():
        counts.update(count_image(detections, labels[stem]))
    return {k: counts[k] for k in KINDS}


def load_labels():
    gt = json.loads((ROOT / "data/visdrone_val_coco.json").read_text())
    stems = {im["id"]: Path(im["file_name"]).stem for im in gt["images"]}
    labels = {stem: [] for stem in stems.values()}
    if len(labels) != 548:
        raise ValueError("Expected the complete 548-image validation set")
    for ann in gt["annotations"]:
        labels[stems[ann["image_id"]]].append(ann)
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results/final_diagnostics.csv")
    out = parser.parse_args().out
    labels = load_labels()
    rows = []
    for name, (tag, suffix) in MODELS.items():
        for seed in (0, 1):
            stem = f"yolo26l_vd30s{seed}{tag}_r612_576x1024_{suffix}"
            path = ROOT / "results/board/predictions" / (stem + ".json")
            meta = json.loads(path.with_suffix(".meta.json").read_text())
            if meta["n_images"] != len(labels) or meta["conf"] > 0.25:
                raise ValueError(f"Wrong validation pass for {stem}")
            rows.append({"row": name, "seed": seed, **evaluate(path, labels)})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(out.read_text())


if __name__ == "__main__":
    main()
