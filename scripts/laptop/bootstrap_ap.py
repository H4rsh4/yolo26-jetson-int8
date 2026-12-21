"""Paired bootstrap over validation images for an accuracy difference between two configurations.

  uv run --no-sync python scripts/laptop/bootstrap_ap.py --a <A seed0 preds> [<A seed1 preds>] --b <B seed0 preds> [...]
      [--reps 2000] [--seed 0] [--check]

Difference = mean over A's files of mAP50-95 minus mean over B's files (the table's "mean over seeds"), computed
on the same resampled image set for both sides (paired). Also AP_small. Prints the full-set difference, the
bootstrap mean, the 95 % percentile interval and P(diff > 0).

How: pycocotools' COCOeval.evaluate() once per file (score.py settings: maxDets 300, areas all and small), then for
each replicate the accumulate step is redone from the per-image match records with each image weighted by how
often it was drawn. Weighting is exactly the same as duplicating the image (a duplicate's detections tie with the
original, which changes no point of the precision envelope). --check confirms that weight 1 for every image
reproduces score.py's numbers.
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT  # noqa: E402

AREAS = [("all", [0, 1e10]), ("small", [0, 32 ** 2])]


def load_gt(gt_path):
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(gt_path))


class Prepared:
    """Per (category, area): detections sorted as pycocotools sorts them, with image index, TP/FP per IoU threshold,
    and per-image counts of non-ignored ground truth."""

    def __init__(self, gt, pred_path, img_ids):
        stem_to_id = {Path(im["file_name"]).stem: im["id"] for im in gt.dataset["images"]}
        dets = json.loads(Path(pred_path).read_text())
        for d in dets:
            if isinstance(d["image_id"], str):
                d["image_id"] = stem_to_id[d["image_id"]]
        with contextlib.redirect_stdout(io.StringIO()):
            dt = gt.loadRes(dets)
            E = COCOeval(gt, dt, "bbox")
            E.params.imgIds = img_ids
            E.params.maxDets = [300]
            E.params.areaRng = [a for _, a in AREAS]
            E.params.areaRngLbl = [n for n, _ in AREAS]
            E.evaluate()
        p = E.params
        self.T = len(p.iouThrs)
        self.recThrs = p.recThrs
        nI, nA, nK = len(p.imgIds), len(p.areaRng), len(p.catIds)
        self.blocks = {}   # (k, a) -> dict
        for k in range(nK):
            for a in range(nA):
                scores, img, tp, fp = [], [], [], []
                npig = np.zeros(nI)
                for i in range(nI):
                    e = E.evalImgs[k * nA * nI + a * nI + i]
                    if e is None:
                        continue
                    s = np.asarray(e["dtScores"][:300])
                    dtm = e["dtMatches"][:, :300]
                    dtig = e["dtIgnore"][:, :300]
                    npig[i] = np.count_nonzero(e["gtIgnore"] == 0)
                    if s.size:
                        scores.append(s); img.append(np.full(s.size, i))
                        tp.append(np.logical_and(dtm, np.logical_not(dtig))); fp.append(np.logical_and(np.logical_not(dtm), np.logical_not(dtig)))
                if scores:
                    s = np.concatenate(scores)
                    order = np.argsort(-s, kind="mergesort")
                    blk = {"img": np.concatenate(img)[order], "tp": np.concatenate(tp, axis=1)[:, order].astype(float),
                           "fp": np.concatenate(fp, axis=1)[:, order].astype(float), "npig": npig}
                else:
                    blk = {"img": np.zeros(0, int), "tp": np.zeros((self.T, 0)), "fp": np.zeros((self.T, 0)), "npig": npig}
                self.blocks[(k, a)] = blk
        self.nK, self.nA, self.nI = nK, nA, nI

    def ap(self, w):
        """{area: AP (points)} for image weights w (counts), as score.ap_of: mean over valid (T, R, K) entries."""
        out = {}
        R = len(self.recThrs)
        for a, (name, _) in enumerate(AREAS):
            vals = []
            for k in range(self.nK):
                b = self.blocks[(k, a)]
                npig = float(np.dot(w, b["npig"]))
                if npig == 0:
                    continue                                   # pycocotools leaves -1: not averaged
                wd = w[b["img"]]
                tps = np.cumsum(b["tp"] * wd, axis=1)
                fps = np.cumsum(b["fp"] * wd, axis=1)
                q = np.zeros((self.T, R))
                if tps.shape[1]:
                    rc = tps / npig
                    den = tps + fps
                    pr = np.divide(tps, den, out=np.zeros_like(tps), where=den > 0)
                    pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]      # precision envelope
                    for t in range(self.T):
                        inds = np.searchsorted(rc[t], self.recThrs, side="left")
                        ok = inds < rc.shape[1]
                        q[t, ok] = pr[t, inds[ok]]
                vals.append(q)
            out[name] = 100 * float(np.mean(vals)) if vals else float("nan")
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True, help="prediction files of configuration A (one per seed)")
    ap.add_argument("--b", nargs="+", required=True, help="prediction files of configuration B (one per seed)")
    ap.add_argument("--gt", default=str(ROOT / "data" / "visdrone_val_coco.json"))
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="compare weight-1 AP with each file's .metrics.json")
    ap.add_argument("--json", help="write the result here")
    args = ap.parse_args()
    gt = load_gt(args.gt)
    img_ids = sorted(gt.getImgIds())
    A = [Prepared(gt, f, img_ids) for f in args.a]
    B = [Prepared(gt, f, img_ids) for f in args.b]
    n = len(img_ids)
    ones = np.ones(n)
    full = {}
    for name, side, files in (("a", A, args.a), ("b", B, args.b)):
        v = [s.ap(ones) for s in side]
        full[name] = {k: float(np.mean([x[k] for x in v])) for k in ("all", "small")}
        if args.check:
            for f, x in zip(files, v):
                mp = Path(f).with_suffix(".metrics.json")
                if mp.exists():
                    m = json.loads(mp.read_text())
                    print(f"check {Path(f).name}: mAP {x['all']:.4f} vs {m['map50_95']:.4f}, AP_S {x['small']:.4f} vs {m['ap_small']:.4f}")
    d_full = {k: full["a"][k] - full["b"][k] for k in ("all", "small")}
    rng = np.random.default_rng(args.seed)
    diffs = {"all": [], "small": []}
    for _ in range(args.reps):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        a = [s.ap(w) for s in A]; b = [s.ap(w) for s in B]
        for k in diffs:
            diffs[k].append(np.mean([x[k] for x in a]) - np.mean([x[k] for x in b]))
    res = {"a": args.a, "b": args.b, "n_images": n, "reps": args.reps, "seed": args.seed, "full_a": full["a"], "full_b": full["b"]}
    for k, lab in (("all", "mAP50-95"), ("small", "AP_small")):
        d = np.array(diffs[k])
        lo, hi = np.percentile(d, [2.5, 97.5])
        res[k] = {"diff": d_full[k], "boot_mean": float(d.mean()), "ci95": [float(lo), float(hi)], "p_gt0": float((d > 0).mean()),
                  "sd": float(d.std(ddof=1))}
        print(f"{lab}: A {full['a'][k]:.2f}  B {full['b'][k]:.2f}  A-B {d_full[k]:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  "
              f"sd {d.std(ddof=1):.2f}  P(A>B) {(d > 0).mean():.3f}  ({args.reps} paired resamples of {n} images)")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
