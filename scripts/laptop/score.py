"""Score COCO-format detections against data/visdrone_val_coco.json with
pycocotools. One evaluator for every accuracy number in the project.

  .venv\\Scripts\\python scripts\\laptop\\score.py results\\board\\predictions\\yolo26m_vd_576x1024_fp16.json
  .venv\\Scripts\\python scripts\\laptop\\score.py results\\laptop\\predictions\\<name>.json --label "m, 10 ep, PyTorch"

Detections may use the file stem or the integer id as image_id, and
category_id = class index + 1. maxDets is 300 (the end-to-end head's output
count) instead of COCO's 100, because VisDrone images hold many objects.
Writes <predictions>.metrics.json and appends a row to results/accuracy.csv.
"""
import argparse
import contextlib
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, NAMES  # noqa: E402

MAX_DETS = [1, 10, 300]


AREAS = {"all": 0, "small": 1, "medium": 2, "large": 3}


def ap_of(E, iou=None, area="all", k=None):
    """AP from E.eval['precision'] [T, R, K, A, M] at maxDets 300, averaged like
    pycocotools (mean over valid entries). Computed directly because
    COCOeval.summarize() hard-codes maxDets=100 for its first line and
    returns -1 once maxDets is changed."""
    p = E.eval["precision"][..., AREAS[area], -1]   # [T, R, K]
    if iou is not None:
        p = p[[int(np.argmin(np.abs(E.params.iouThrs - iou)))]]
    if k is not None:
        p = p[:, :, k]
    p = p[p > -1]
    return float(p.mean()) if p.size else float("nan")


def score_file(pred_path, gt_path=None, label="", csv_path=None):
    """Score one detections file; write <pred>.metrics.json; append to csv_path (if given). Returns the metrics dict."""
    gt_path = gt_path or str(ROOT / "data" / "visdrone_val_coco.json")
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_path))
    stem_to_id = {Path(im["file_name"]).stem: im["id"] for im in gt.dataset["images"]}
    dets = json.loads(Path(pred_path).read_text())
    for d in dets:
        if isinstance(d["image_id"], str):
            d["image_id"] = stem_to_id[d["image_id"]]
    missing = set(stem_to_id.values()) - {d["image_id"] for d in dets}
    if missing:
        print(f"note: {len(missing)} of {len(stem_to_id)} images have no detections")
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets) if dets else None
    if dt is None:
        raise SystemExit("no detections")
    E = COCOeval(gt, dt, "bbox")
    E.params.maxDets = MAX_DETS
    with contextlib.redirect_stdout(io.StringIO()):
        E.evaluate()
        E.accumulate()
    pred = Path(pred_path).resolve()
    m = {"pred": str(pred.relative_to(ROOT)) if ROOT in pred.parents else str(pred),
         "label": label, "n_images": len(stem_to_id), "n_detections": len(dets),
         "map50_95": 100 * ap_of(E), "map50": 100 * ap_of(E, iou=0.5), "map75": 100 * ap_of(E, iou=0.75),
         "ap_small": 100 * ap_of(E, area="small"), "ap_medium": 100 * ap_of(E, area="medium"),
         "ap_large": 100 * ap_of(E, area="large"),
         **{f"ap_{n}": 100 * ap_of(E, k=k) for k, n in enumerate(NAMES)},
         "max_dets": MAX_DETS[-1], "scored_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(pred_path).with_suffix(".metrics.json").write_text(json.dumps(m, indent=2))
    if csv_path:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        new = not Path(csv_path).exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(m))
            if new:
                w.writeheader()
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()})
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--gt", default=str(ROOT / "data" / "visdrone_val_coco.json"))
    ap.add_argument("--label", default="")
    ap.add_argument("--csv", default=str(ROOT / "results" / "accuracy.csv"))
    args = ap.parse_args()
    m = score_file(args.pred, args.gt, args.label, args.csv)
    print(f"\nmAP50-95 {m['map50_95']:.2f}  mAP50 {m['map50']:.2f}  AP_small {m['ap_small']:.2f}  "
          f"AP pedestrian {m['ap_pedestrian']:.2f}  AP people {m['ap_people']:.2f}  (points, maxDets 300)")


if __name__ == "__main__":
    main()
