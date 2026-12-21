"""INT8 sensitivity on the laptop GPU: where does an explicit-quantization (Q/DQ) model lose its accuracy?

For each YOLO26 module /model.<i>/ in turn, the Q/DQ pairs in front of that module's nodes are removed (the
same surgery as the _qdq-s8 variant, quantize_onnx.strip_qdq_inputs), so that one module runs in FP16 and the
rest stay INT8 with unchanged scales. Each variant is built with the board's build_engine.py, run with the
board's eval_trt.py and scored with score.py. The recovery of a variant is the share of the INT8 loss it wins
back: (mAP(variant) - mAP(INT8)) / (mAP(FP16) - mAP(INT8)).

  uv run --no-sync python scripts/laptop/int8_sweep.py models/onnx/yolo26l_vd5s0_576x1024_qdq.onnx
  uv run --no-sync python scripts/laptop/int8_sweep.py <qdq.onnx> --modules 22 23 --extra models/onnx/<other>_qdq.onnx

Scored on the SELECTION set by default: a fixed 548-image subset of VisDrone test-dev (seed 0,
data/testdev_sel548.txt, ground truth data/visdrone_testdev_sel548_coco.json, made by make_coco_gt.py). The
val images report results; they never choose a recipe. Laptop engines run other kernels than the Jetson's, so
latency here means nothing; the accuracy of a Q/DQ engine is fixed by its scales and carries over.

Everything goes under models/onnx/test/int8_sweep/<stem>[_<run-name>]/; the table goes to
results/int8_sweep_<stem>[_<run-name>].csv.
Finished variants are reused (delete their predictions to redo them).
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "laptop"))
PY = sys.executable
SEL_IMAGES = ROOT / "datasets" / "VisDrone" / "images" / "testdev_sel548"
SEL_GT = ROOT / "data" / "visdrone_testdev_sel548_coco.json"
# SWEEP_TIMING_CACHE: another cache file for a second sweep running at the same time (two writers would clash).
TIMING_CACHE = Path(os.environ.get("SWEEP_TIMING_CACHE", ROOT / "models" / "onnx" / "test" / "laptop_trt" / "engines" / "timing.cache"))
CALIB_LIST = ROOT / "data" / "calib_train512.txt"
MODULE_RE = re.compile(r"^/model\.(\d+)/")


def run(cmd, quiet=False):
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=quiet, text=True)
    if r.returncode:
        if quiet:
            print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"failed ({r.returncode}): {cmd[1]}")


def module_nodes(model):
    """{module index: [node names]} for the compute nodes (not Q/DQ) of each /model.<i>/ module."""
    out = {}
    for n in model.graph.node:
        m = MODULE_RE.match(n.name)
        if m and n.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            out.setdefault(int(m.group(1)), []).append(n.name)
    return out


def evaluate(onnx_path, precision, tag, work, args):
    """Build (if needed), run and score one ONNX; returns the metrics dict plus the build record."""
    eng = work / "engines" / f"{tag}.engine"
    pred = work / "predictions" / f"{tag}.json"
    if not pred.with_suffix(".metrics.json").exists():
        if not eng.exists():
            extra = ["--calib-list", CALIB_LIST] if precision == "int8-implicit" else []
            run([PY, "scripts/board/build_engine.py", "--onnx", onnx_path, "--precision", precision, "--out", eng,
                 "--timing-cache", TIMING_CACHE, "--records-dir", work / "engines" / "records", *extra], quiet=True)
        if not pred.exists():
            run([PY, "scripts/board/eval_trt.py", "--engine", eng, "--images", args.images, "--out", pred,
                 "--expect-images", args.expect_images, "--session", "int8-sweep", "--board", "laptop-rtx4060"],
                quiet=True)
        run([PY, "scripts/laptop/score.py", pred, "--gt", args.gt, "--label", f"int8 sweep {tag}",
             "--csv", work / "scores.csv"], quiet=True)
        if not args.keep_engines and eng.exists():
            eng.unlink()
    met = json.loads(pred.with_suffix(".metrics.json").read_text())
    rec = eng.with_suffix(".build.json")
    met["int8_share"] = json.loads(rec.read_text()).get("int8_share") if rec.exists() else None
    return met


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("qdq", help="the _qdq.onnx to dissect")
    ap.add_argument("--fp", help="its floating-point ONNX (default: the qdq path without _qdq)")
    ap.add_argument("--modules", nargs="*", type=int, help="module indices to try in FP16 (default: all)")
    ap.add_argument("--groups", nargs="*", default=[],
                    help="extra variants in FP16: name=i,j,k-l (module indices, e.g. neck=11-22) or name=re:<regex> "
                         "(compute nodes whose name matches, e.g. box=re:one2one_cv2)")
    ap.add_argument("--run-name", default="", help="separate folder and csv for this run (e.g. another calibration)")
    ap.add_argument("--extra", nargs="*", default=[], help="other Q/DQ ONNX files to score as they are")
    ap.add_argument("--implicit", action="store_true",
                    help="also TensorRT's own (implicit, deprecated) entropy calibration of the FP ONNX on the same "
                         "512 train images: a check on the Q/DQ placement, independent of ModelOpt")
    ap.add_argument("--images", default=str(SEL_IMAGES))
    ap.add_argument("--gt", default=str(SEL_GT))
    ap.add_argument("--expect-images", type=int, default=548)
    ap.add_argument("--keep-engines", action="store_true")
    ap.add_argument("--keep-onnx", action="store_true")
    args = ap.parse_args()

    import onnx
    from quantize_onnx import strip_qdq_inputs

    qdq = Path(args.qdq)
    fp = Path(args.fp) if args.fp else qdq.with_name(qdq.name.replace("_qdq", ""))
    stem = fp.stem
    suffix = f"_{args.run_name}" if args.run_name else ""
    shared = ROOT / "models" / "onnx" / "test" / "int8_sweep" / stem      # the FP16 reference lives here
    work = shared.with_name(stem + suffix)
    for d in ("engines", "predictions", "onnx"):
        (work / d).mkdir(parents=True, exist_ok=True)
        (shared / d).mkdir(parents=True, exist_ok=True)
    split = Path(args.images).name

    rows = []

    def add(variant, what, met):
        rows.append({"variant": variant, "fp16_part": what, "map50_95": met["map50_95"], "map50": met["map50"],
                     "ap_small": met["ap_small"], "int8_share": met["int8_share"]})
        print(f"  {variant:14} {what:34} mAP50-95 {met['map50_95']:6.2f}  AP_S {met['ap_small']:6.2f}", flush=True)

    add("fp16", "everything (no Q/DQ)", evaluate(fp, "fp16", "fp16", shared, args))
    add("int8", "nothing (all Q/DQ kept)", evaluate(qdq, "int8", "int8", work, args))
    if args.implicit:
        add("trt-implicit", "TensorRT's own calibration (no Q/DQ)", evaluate(fp, "int8-implicit", "trt-implicit", work, args))
    for x in args.extra:
        x = Path(x)
        where = "" if x.parent.resolve() == fp.parent.resolve() else x.parent.name + ":"
        label = where + (x.stem.replace(stem, "").lstrip("_") or x.stem)
        add(label, f"as built ({where}{x.name})", evaluate(x, "int8", "extra_" + label.replace(":", "_"), work, args))

    base = None
    nodes = None
    variants = []
    for g in args.groups:
        name, spec = g.split("=", 1)
        if spec.startswith("re:"):
            variants.append((f"fp-{name}", spec[3:]))
            continue
        idx = set()
        for part in spec.split(","):
            a, _, b = part.partition("-")
            idx |= set(range(int(a), int(b or a) + 1))
        variants.append((f"fp-{name}", sorted(idx)))
    for i in (args.modules if args.modules is not None else None) or []:
        variants.append((f"fp-m{i:02d}", [i]))
    if args.modules is None:
        base = onnx.load(str(qdq))
        nodes = module_nodes(base)
        variants += [(f"fp-m{i:02d}", [i]) for i in sorted(nodes)]

    for variant, idx in variants:
        pred = work / "predictions" / f"{variant}.json"
        if isinstance(idx, str):
            what = f"nodes ~ {idx}"[:34]
        else:
            what = "module " + ", ".join(map(str, idx)) if len(idx) < 6 else f"modules {idx[0]}-{idx[-1]}"
        if not pred.with_suffix(".metrics.json").exists():
            if base is None:
                base = onnx.load(str(qdq))
                nodes = module_nodes(base)
            if isinstance(idx, str):
                names = [n for ns in nodes.values() for n in ns if re.search(idx, n)]
            else:
                names = [n for i in idx for n in nodes.get(i, [])]
            if not names:
                print(f"skip {variant}: no nodes in modules {idx}")
                continue
            m = onnx.ModelProto()
            m.CopyFrom(base)
            out, bypassed = strip_qdq_inputs(m, names)
            path = work / "onnx" / f"{stem}_qdq_{variant}.onnx"
            onnx.save(out, str(path))
            print(f"{variant}: bypassed {bypassed} Q/DQ inputs of {len(names)} nodes", flush=True)
            met = evaluate(path, "int8", variant, work, args)
            if not args.keep_onnx:
                path.unlink()
        else:
            met = evaluate(None, "int8", variant, work, args)
        add(variant, what, met)

    fp_map, q_map = rows[0]["map50_95"], rows[1]["map50_95"]
    fp_s, q_s = rows[0]["ap_small"], rows[1]["ap_small"]
    for r in rows:
        r["recovered"] = (r["map50_95"] - q_map) / (fp_map - q_map) if fp_map != q_map else float("nan")
        r["recovered_aps"] = (r["ap_small"] - q_s) / (fp_s - q_s) if fp_s != q_s else float("nan")
        r["split"] = split
    out_csv = ROOT / "results" / f"int8_sweep_{stem}{suffix}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "variant", "fp16_part", "map50_95", "map50", "ap_small",
                                          "recovered", "recovered_aps", "int8_share"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\n{split}: FP16 {fp_map:.2f}, INT8 {q_map:.2f} (loss {fp_map - q_map:.2f} points mAP50-95)")
    for r in sorted(rows[2:], key=lambda r: -r["map50_95"]):
        print(f"  {r['variant']:14} {r['fp16_part']:34} {r['map50_95']:6.2f}  recovers {100 * r['recovered']:5.1f}%"
              f"  AP_S {r['ap_small']:6.2f} ({100 * r['recovered_aps']:5.1f}%)")
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
