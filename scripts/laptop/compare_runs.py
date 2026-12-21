"""Compare two Colab jobs that ran the same recipe, e.g. the 2026-11-05 l and m
fine-tunes (tag a100) with their reruns (tag a100b). Per model:
  - pycocotools scores (fixed 1024x576 letterbox, maxDets 300, last.pt);
  - Ultralytics' own val mAP50-95 after every epoch, and minutes per epoch;
  - every training argument that differs.
Then the m-vs-l gap in both jobs, and each job's environment.

  .venv\\Scripts\\python scripts\\laptop\\compare_runs.py --old-tag a100 --new-tag a100b

run_colab.sh calls it at the end of a Colab job. Writes
results/colab/compare_<old>_vs_<new>_e<epochs>.md. Same seed and recipe, so
differences come only from GPU nondeterminism and library versions; any score
that moves by more than --tol points is flagged.
"""
import argparse
import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCORES = [("map50_95", "mAP50-95"), ("ap_small", "AP_S"), ("map50", "mAP50"),
          ("ap_pedestrian", "AP pedestrian"), ("ap_people", "AP people")]
PATH_ARGS = {"model", "data", "project", "name", "save_dir"}   # differ by location or name only


def find_run(name, dirs):
    return next((d / name for d in dirs if (d / name / "results.csv").exists()), None)


def epochs_of(run):
    with open(run / "results.csv", newline="") as f:
        return [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]


def scores_of(name):
    p = ROOT / "results" / "laptop" / "predictions" / f"{name}_pt.metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def env_of(tag):
    d = ROOT / "results" / "colab"
    for p in sorted(d.glob(f"env_{tag}.txt")) + sorted(d.glob(f"env_{tag}_*.txt")):
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("python "):
                return ln
    return "not recorded"


def r1(v):
    return round(v, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-tag", default="a100")
    ap.add_argument("--new-tag", default="a100b")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--sizes", nargs="+", default=list("nsml"))
    ap.add_argument("--runs", action="append", default=[],
                    help="another folder holding run folders (Colab: the Drive folder); runs/train is always searched")
    ap.add_argument("--tol", type=float, default=0.5, help="flag score differences above this many points")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dirs = [ROOT / "runs" / "train"] + [Path(p) for p in a.runs]
    old, new = a.old_tag, a.new_tag

    out = [f"# Rerun check: {old} vs. {new}, {a.epochs}-epoch fine-tunes", "",
           f"- `{old}`: {env_of(old)}", f"- `{new}`: {env_of(new)}", "",
           f"Scores in points: pycocotools, fixed 1024x576 letterbox, maxDets 300, last.pt. Cells read old -> new "
           f"(difference); `!!` marks a difference above {a.tol}. Ultralytics' val uses its own letterbox, so its "
           "column is a training-curve check, not a reported score.", "",
           "| Run | " + " | ".join(lbl for _, lbl in SCORES) + " | Ultralytics val mAP50-95, last epoch | min/epoch |",
           "|---" * (len(SCORES) + 3) + "|"]
    curves, argnotes, flagged, compared = [], [], [], 0
    got = {}                                            # (job, size, seed) -> scores
    for seed in a.seeds:
        for s in a.sizes:
            on, nn = f"{s}_vd_e{a.epochs}_s{seed}_{old}", f"{s}_vd_e{a.epochs}_s{seed}_{new}"
            so, sn = scores_of(on), scores_of(nn)
            ro, rn = find_run(on, dirs), find_run(nn, dirs)
            if so:
                got[("old", s, seed)] = so
            if sn is None or rn is None:
                out.append(f"| {nn} | not run yet |" + " |" * (len(SCORES) + 1))
                continue
            got[("new", s, seed)] = sn
            en = epochs_of(rn)
            eo = epochs_of(ro) if ro else None
            both = so is not None and eo is not None
            compared += both

            def cell(vo, vn, label=None):    # label given: a score, checked against the tolerance
                if vo is None:
                    return f"{vn:.1f}"
                d = vn - vo
                flag = label is not None and abs(d) > a.tol
                if flag:
                    flagged.append(f"{s} {label} {d:+.1f}")
                return f"{vo:.1f} -> {vn:.1f} ({d:+.1f}){' !!' if flag else ''}"

            def val(rows):
                return 100 * float(rows[-1]["metrics/mAP50-95(B)"])

            def mpe(rows):
                return float(rows[-1]["time"]) / len(rows) / 60

            row = [cell(so[k] if so else None, sn[k], lbl) for k, lbl in SCORES]
            row += [cell(val(eo) if eo else None, val(en)), cell(mpe(eo) if eo else None, mpe(en))]
            out.append(f"| {nn} | " + " | ".join(row) + " |")
            if both:
                curve = lambda rows: " ".join(f"{100 * float(r['metrics/mAP50-95(B)']):.1f}" for r in rows)
                curves.append(f"- {s}, seed {seed}: old {curve(eo)}; new {curve(en)}")
                ao = yaml.safe_load((ro / "args.yaml").read_text(encoding="utf-8"))
                an = yaml.safe_load((rn / "args.yaml").read_text(encoding="utf-8"))
                diff = sorted(k for k in set(ao) | set(an) if k not in PATH_ARGS and ao.get(k) != an.get(k))
                argnotes.append(f"- {s}, seed {seed}: " + ("identical apart from paths and names" if not diff else
                                ", ".join(f"`{k}` {ao.get(k)!r} -> {an.get(k)!r}" for k in diff)))

    if curves:
        out += ["", "Ultralytics val mAP50-95 after each epoch (%):", *curves]
    if argnotes:
        out += ["", "Training arguments, old vs. new:", *argnotes]
    gaps = []
    for job in ("old", "new"):
        for seed in a.seeds:
            l_, m_ = got.get((job, "l", seed)), got.get((job, "m", seed))
            if l_ and m_:
                gaps.append(f"- {job} (`{old if job == 'old' else new}`), seed {seed}: m is "
                            f"{r1(l_['map50_95']) - r1(m_['map50_95']):.1f} behind l on mAP50-95 and "
                            f"{r1(l_['ap_small']) - r1(m_['ap_small']):.1f} on AP_S (floor 2.0)")
    if gaps:
        out += ["", "m vs. l, from the rounded values:", *gaps]
    out += [""]
    if not compared:
        out.append("No model has both an earlier and a new run yet.")
    elif flagged:
        out.append(f"{compared} model(s) compared. Differences above {a.tol} points: {', '.join(flagged)}.")
    else:
        out.append(f"{compared} model(s) compared. Every score is within {a.tol} points of the earlier run.")

    text = "\n".join(out) + "\n"
    print(text)
    dst = Path(a.out) if a.out else ROOT / "results" / "colab" / f"compare_{old}_vs_{new}_e{a.epochs}.md"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
