"""Second-round numbers, table and figures from the board results, the Colab accuracy and the ONNX cost.

  uv run --no-sync python scripts/laptop/summarize_m2.py
  uv run --no-sync python scripts/laptop/summarize_m2.py --board-dir <dir> --root <dir> --out-tex <f> ...

Writes results/numbers/numbers_m2.tex (\\expandafter\\def\\csname num@<key>\\endcsname{<value>}, as numbers.tex),
results/m2_table.md and figures/tradeoff_m2_{p99,energy}.{pdf,png}. A key whose inputs are missing is
not written (the table prints TBD).

Inputs (all relative to --root unless given):
  <board-dir>/efficiency.csv       one row per run; only run_type=final, dry_run=False. The P50/P99 are recomputed
                                   from <board-dir>/<raw_file> (nearest-rank P99, as bench_trt.py) when it exists.
  <board-dir>/engines/<stem>.build.json   layer counts by precision (fallback: efficiency.csv layer_precision_counts)
  <board-dir>/predictions/<stem>.json     board detections; scored here (score.py, pycocotools, maxDets 300,
                                   data/visdrone_val_coco.json) if <stem>.metrics.json is missing
  results/{laptop,colab}/predictions|accuracy_*   PyTorch accuracy of the --epochs Colab runs
  runs/train/<x>_vd_e<epochs>_s<seed>*/results.csv      epoch times
  results/model_cost.csv           parameters and GMACs from count_macs.py (rows for any ONNX in --onnx-dir that
                                   are missing from it are counted on the fly)

Engine stems: yolo26<x>_576x1024_<prec> is a first-round COCO-weight engine (feeds only the m1- keys);
yolo26<x>_vd<E>s<S>_576x1024[_qdq|_qdq-s8|_qdq-cls]_<prec> is a second-round engine of E epochs and seed S,
configuration <x>-fp16 (no _qdq), <x>-int8 (_qdq), <x>-int8s8 (_qdq-s8), <x>-int8cls (_qdq-cls). Only E == --epochs (default 30) counts. Latency and energy use
seed 0 engines only; board accuracy uses every seed.
Rows with telemetry_warnings are ignored; per session and engine the last remaining attempt is used.
Aggregation: then the median across sessions; range = max - min.

Keys (<cfg> in m-fp16 m-int8 m-int8cls m-int8s8 l-fp16 l-int8 l-int8cls l-int8s8 n-fp16 s-fp16 ..., <x> in n s m l):
  <cfg>-p50 <cfg>-p99 (ms, 1 dec)  <cfg>-p50spread <cfg>-p99spread (ms, 2 dec)  <cfg>-mj <cfg>-mjspread (mJ, int)
  <cfg>-sessions <cfg>-netms <cfg>-resizems <cfg>-postms (1 dec)  <cfg>-int8share (%, int; layers with any INT8 input or output)  <cfg>-layers
  <cfg>-convint8 <cfg>-convtotal (convolutions running INT8, from .build.json conv_layers)
  <cfg>-map <cfg>-map50 <cfg>-aps (board engine accuracy, mean over seeds, %, 1 dec)  <cfg>-mapspread
  <cfg>-apsspread (|s0-s1|, 1 dec, two seeds)  <cfg>-mapseeds
  <x>-pt-map <x>-pt-map50 <x>-pt-aps <x>-pt-mapspread <x>-pt-apsspread <x>-pt-seeds
  <x>-ep <x>-epmin (min/epoch, 1 dec) <x>-trainh (hours/run, 1 dec)  train-gpu (from results/colab/env_*_e<epochs>_*.txt)  train-batch (args.yaml)
  <x>-params <x>-gmacs (1 dec) <x>-costsrc (vd or coco: which ONNX the cost was counted on)
  board idle-w (W, 2 dec) trt torch-board torch-board-full
  m1-gap-lm-map m1-gap-lm-aps (rounded first-round l - m)  d-m1-mfp16-p99 d-m1-lfp16-p99 (this P99 - first-round P99, ms, 1 dec)
  d-l-int8-map d-l-int8-aps (l-int8 - l-fp16, rounded values)
  gap-lm-map gap-lm-aps d-lint8-mfp16-map d-lint8-mfp16-aps
  r-lfp16-lint8-p99 r-mfp16-mint8-p99 r-lfp16-mfp16-p99 (2 dec) mfp16-margin target-ms
  m1-<x>-fp16-p50 m1-<x>-fp16-p99 m1-<x>-fp16-mj (x = n s m l)  m1-l-map m1-l-aps m1-m-map m1-m-aps m1-board
  Laptop INT8 diagnostics (not board numbers; int8_diag_keys): sw-<v>-map sw-<v>-aps sw-<v>-rec (yolo26l on the
  548-image test-dev selection subset; v = fp16 int8 implicit s8 max maxs8 mixcls backbone neck box cls last
  lastcls lastbox mNN maxint8 maxhead maxcls ...; rec = % of the entropy-INT8 loss won back) sw-loss sw-loss-aps
  sw-ep sw-nimg sw-amax-{ent,max}-{lo,hi}; lv-<cfg>-map lv-<cfg>-aps lv-d-<x>-<v> lv-ep (laptop TensorRT on val)
Differences of accuracy are taken between the rounded (printed) values so text and table agree.
"""
import argparse
import csv
import glob
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT as PROJECT  # noqa: E402

TARGET_MS = 33.3
STEM = re.compile(r"^yolo26([nslmx])(?:_vd(\d+)s(\d+))?_(\d+x\d+)(_qdq-s8|_qdq-cls|_qdq)?_(fp16|int8)$")
ORDER = ["m-fp16", "m-int8", "m-int8cls", "m-int8s8", "l-fp16", "l-int8", "l-int8cls", "l-int8s8", "s-fp16", "n-fp16"]
LABEL = {"fp16": "FP16", "int8": "INT8 (all layers)", "int8cls": "INT8, class branch FP", "int8s8": "INT8, stride-8 branch FP"}
SHORT = {"fp16": "FP16", "int8": "INT8", "int8cls": "INT8-cls", "int8s8": "INT8-s8"}


def parse_stem(stem):
    """-> dict(x, epochs, seed, cfg) ; cfg is None for COCO (first-round) engines."""
    m = STEM.match(stem)
    if not m:
        return None
    x, ep, seed, _, q, prec = m.groups()
    d = {"x": x, "epochs": int(ep) if ep else None, "seed": int(seed) if seed else None, "cfg": None, "coco": ep is None}
    if prec == "fp16" and not q:
        d["cfg"] = f"{x}-fp16"
    elif prec == "int8" and q == "_qdq":
        d["cfg"] = f"{x}-int8"
    elif prec == "int8" and q == "_qdq-s8":
        d["cfg"] = f"{x}-int8s8"
    elif prec == "int8" and q == "_qdq-cls":
        d["cfg"] = f"{x}-int8cls"
    return d


def nearest_rank(v, pct):
    s = sorted(v)
    return s[max(1, math.ceil(pct * len(s) / 100)) - 1]


def read_raw(board, row):
    p = Path(board) / row.get("raw_file", "")
    if row.get("raw_file") and p.is_file():
        v = [float(r["latency_ms"]) for r in csv.DictReader(open(p, newline=""))]
        if v:
            return statistics.median(v), nearest_rank(v, 99)
    return float(row["lat_p50_ms"]), float(row["lat_p99_ms"])


def session_values(board, rows):
    """One dict of per-session values from the (usually one) final rows of that engine in that session."""
    p = [read_raw(board, r) for r in rows]
    med = lambda k: statistics.median(float(r[k]) for r in rows)
    return {"p50": statistics.median(x[0] for x in p), "p99": statistics.median(x[1] for x in p),
            "mj": med("energy_mj"), "net": med("split_network_p50_ms"), "resize": med("split_resize_p50_ms"),
            "post": med("split_cpu_post_p50_ms"), "idle_w": med("idle_mw") / 1000}


def counts_of(s):
    """'fp16=310;fp32=1' -> {'fp16': 310, 'fp32': 1}"""
    out = {}
    for part in (s or "").split(";"):
        if "=" in part:
            k, v = part.split("=")
            out[k.strip()] = int(v)
    return out


def rng(v):
    return (min(v), statistics.median(v), max(v))


def fmt(v, nd):
    return f"{v:.{nd}f}"


def tex_escape(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")


def load_metrics_for(pred, args, ctx):
    """Metrics for a detections file; scores it if no .metrics.json is next to it."""
    mp = Path(pred).with_suffix(".metrics.json")
    if not mp.exists() and not args.no_score:
        import score
        print(f"scoring {pred}")
        return score.score_file(pred, args.gt, label=Path(pred).stem, csv_path=args.accuracy_csv)
    return json.loads(mp.read_text()) if mp.exists() else None


def pt_accuracy(args, root):
    """{(x, seed): metrics} for the PyTorch --epochs Colab runs (metrics.json first, then accuracy_*.csv rows)."""
    found = {}
    pat = re.compile(r"^([nslmx])_vd_e(\d+)_s(\d+)")
    for d in args.pt_dirs:
        for p in sorted(Path(d).glob("*_pt.metrics.json"), key=lambda p: p.stat().st_mtime):
            m = pat.match(p.name)
            if m and int(m.group(2)) == args.epochs:
                found[(m.group(1), int(m.group(3)))] = json.loads(p.read_text())
    for d in args.colab_dirs:
        for p in sorted(Path(d).glob("accuracy_*.csv")):
            for r in csv.DictReader(open(p, newline="")):
                m = pat.match(Path(r["pred"]).name)
                if m and int(m.group(2)) == args.epochs and (m.group(1), int(m.group(3))) not in found:
                    found[(m.group(1), int(m.group(3)))] = {k: (float(v) if re.fullmatch(r"-?[\d.]+", v) else v) for k, v in r.items()}
    return found


def m1_pt_accuracy(args):
    out = {}
    for d in args.pt_dirs:
        for x in "nslm":
            c = sorted(Path(d).glob(f"{x}_vd_e5_s0_a100_pt.metrics.json"))
            if c:
                out[x] = json.loads(c[-1].read_text())
    return out


def train_times(args, root):
    """{x: [(epochs, minutes_per_epoch, hours)]} for runs/train/<x>_vd_e<E>_s<seed>*."""
    out = {}
    for p in sorted(Path(args.runs_dir).glob("*_vd_e*_s*/results.csv")):
        m = re.match(r"^([nslmx])_vd_e(\d+)_s(\d+)", p.parent.name)
        if not m or int(m.group(2)) != args.epochs:
            continue
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(p, newline=""))]
        if rows and "time" in rows[-1]:
            t = float(rows[-1]["time"])
            out.setdefault(m.group(1), []).append((len(rows), t / len(rows) / 60, t / 3600))
    return out


def model_cost(args):
    """{x: (params_M, gmacs, 'vd'|'coco')}, preferring the 10-class VisDrone seed-0 ONNX over the COCO stand-in."""
    import count_macs
    rows = {}
    p = Path(args.model_cost)
    if p.exists():
        rows = {r["file"]: r for r in csv.DictReader(open(p, newline=""))}
    od = Path(args.onnx_dir)
    if od.is_dir():
        for f in sorted(od.glob("*.onnx")):
            if f.name not in rows and not f.stem.endswith(("_qdq", "_qdq-s8", "_qdq-cls")):
                try:
                    r = count_macs.count(f)
                    rows[f.name] = {"file": f.name, "params_M": r["params_M"], "gmacs": r["gmacs"]}
                except Exception as e:  # noqa: BLE001
                    print(f"warning: could not count {f.name}: {e}")
    out = {}
    for x in "nslmx":
        # Cost depends on the graph, not the weights: any VisDrone export of x (another epoch count or seed) counts as vd.
        other_vd = sorted(n for n in rows if re.fullmatch(rf"yolo26{x}_vd\d+s\d+_576x1024\.onnx", n))
        cands = [(f"yolo26{x}_vd{args.epochs}s0_576x1024.onnx", "vd")] + [(n, "vd") for n in other_vd]
        for name, src in cands + [(f"yolo26{x}_576x1024.onnx", "coco")]:
            if name in rows:
                out[x] = (float(rows[name]["params_M"]), float(rows[name]["gmacs"]), src)
                break
    return out


SWEEP_KEY = {"fp16": "fp16", "int8": "int8", "trt-implicit": "implicit", "qdq-s8": "s8", "calib_max:qdq": "max",
             "calib_max:qdq-s8": "maxs8", "calib_mix:qdq-mixcls": "mixcls"}


def int8_diag_keys(root, epochs):
    """Laptop-only INT8 diagnostics (never board numbers): sw-* from scripts/laptop/int8_sweep.py on the test-dev
    selection subset, lv-* from scripts/laptop/trt_preview.py on val, sw-amax-* from scripts/laptop/qdq_mix.py.
    Uses the --epochs models when they have been swept, else the newest epoch count that has."""
    out = {}
    sweeps = {}
    for p in glob.glob(str(root / "results" / "int8_sweep_yolo26l_vd*s0_576x1024*.csv")):
        m = re.search(r"_vd(\d+)s0_576x1024(?:_(\w[\w-]*))?\.csv$", p)
        if m:
            sweeps.setdefault(int(m.group(1)), {})[m.group(2) or ""] = p
    if sweeps:
        ep = epochs if epochs in sweeps else max(sweeps)
        out["sw-ep"] = str(ep)
        raw = {}   # key -> (mAP50-95, AP_S), unrounded
        for run, prefix in (("", ""), ("entropy-head", ""), ("max", "max")):   # int8_sweep.py --run-name
            if run not in sweeps[ep]:
                continue
            for r in csv.DictReader(open(sweeps[ep][run], newline="")):
                v = r["variant"]
                k = SWEEP_KEY.get(v) or (v[3:] if v.startswith("fp-") else None)
                if k is None or (prefix and k == "fp16"):
                    continue                     # the max run shares the FP16 reference
                raw[prefix + k] = (float(r["map50_95"]), float(r["ap_small"]))   # max run: maxint8, maxhead, ...
        for k, (mp, s) in raw.items():
            out[f"sw-{k}-map"], out[f"sw-{k}-aps"] = fmt(mp, 1), fmt(s, 1)
        if "fp16" in raw and "int8" in raw:
            (f_m, f_s), (q_m, q_s) = raw["fp16"], raw["int8"]
            out["sw-loss"] = fmt(f_m - q_m, 1)
            out["sw-loss-aps"] = fmt(f_s - q_s, 1)
            for k, (mp, s) in raw.items():     # share of the entropy-INT8 loss won back, %, every row on that scale
                if k not in ("fp16", "int8"):
                    out[f"sw-{k}-rec"] = fmt(100 * (mp - q_m) / (f_m - q_m), 0)
            mods = sorted(k for k in raw if re.fullmatch(r"m\d\d", k))
            if mods:   # the largest recovery of any single module except the last (the Detect head)
                out["sw-headmod"] = str(int(mods[-1][1:]))
                out["sw-othermod-rec"] = fmt(max(100 * (raw[k][0] - q_m) / (f_m - q_m) for k in mods[:-1]), 0)
        out["sw-nimg"] = "548"
        mix = root / "models" / "onnx" / "test" / "calib_mix" / f"yolo26l_vd{ep}s0_576x1024_qdq-mixcls.json"
        if mix.exists():
            ch = [c for c in json.loads(mix.read_text())["changed"] if re.search(r"one2one_cv3\.\d\.1/.*\.1/act", c["tensor"])]
            if ch:
                for k, src in (("ent", "base_amax"), ("max", "donor_amax")):
                    out[f"sw-amax-{k}-lo"] = fmt(min(c[src] for c in ch), 0)
                    out[f"sw-amax-{k}-hi"] = fmt(max(c[src] for c in ch), 0)
    lv = root / "models" / "onnx" / "test" / "laptop_trt" / "accuracy_laptop_trt.csv"
    if lv.exists():
        rows = {}
        for r in csv.DictReader(open(lv, newline="")):
            info = parse_stem(Path(r["pred"]).stem)
            if info and info["cfg"] and info["seed"] == 0:
                rows.setdefault(info["epochs"], {})[info["cfg"]] = r      # the last row of a stem wins
        if rows:
            ep = epochs if epochs in rows else max(rows)
            out["lv-ep"] = str(ep)
            for cfg, r in rows[ep].items():
                out[f"lv-{cfg}-map"], out[f"lv-{cfg}-aps"] = fmt(float(r["map50_95"]), 1), fmt(float(r["ap_small"]), 1)
            for x in "lm":
                for v in ("int8", "int8cls", "int8s8"):
                    a, b = out.get(f"lv-{x}-{v}-map"), out.get(f"lv-{x}-fp16-map")
                    if a and b:
                        out[f"lv-d-{x}-{v}"] = fmt(float(a) - float(b), 1)
            a, b = out.get("lv-m-fp16-map"), out.get("lv-l-int8cls-map")
            if a and b:   # positive while M1-C trails the baseline (the summary's wording assumes that)
                out["lv-gap-mfp16-lint8cls"] = fmt(float(a) - float(b), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(PROJECT))
    ap.add_argument("--board-dir")
    ap.add_argument("--pt-dirs", nargs="*", help="dirs with <x>_vd_e<epochs>_s<seed>*_pt.metrics.json")
    ap.add_argument("--colab-dirs", nargs="*", help="dirs with accuracy_*.csv")
    ap.add_argument("--runs-dir")
    ap.add_argument("--onnx-dir")
    ap.add_argument("--model-cost")
    ap.add_argument("--gt")
    ap.add_argument("--accuracy-csv")
    ap.add_argument("--out-tex")
    ap.add_argument("--out-md")
    ap.add_argument("--fig-dir")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--no-score", action="store_true", help="do not score unscored prediction files")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    d = lambda v, rel: v or str(root / rel)
    args.board_dir = d(args.board_dir, "results/board")
    args.pt_dirs = args.pt_dirs or [str(root / "results/laptop/predictions"), str(root / "results/board/predictions")]
    args.colab_dirs = args.colab_dirs or [str(root / "results/colab")]
    args.runs_dir = d(args.runs_dir, "runs/train")
    args.onnx_dir = d(args.onnx_dir, "models/onnx")
    args.model_cost = d(args.model_cost, "results/model_cost.csv")
    args.gt = args.gt or str(next(r / "data/visdrone_val_coco.json" for r in (root, PROJECT) if (r / "data/visdrone_val_coco.json").exists()))
    args.accuracy_csv = d(args.accuracy_csv, "results/accuracy.csv")
    args.out_tex = d(args.out_tex, "results/numbers/numbers_m2.tex")
    args.out_md = d(args.out_md, "results/m2_table.md")
    args.fig_dir = d(args.fig_dir, "figures")
    board = Path(args.board_dir)
    nums = {}

    # ---- board latency / energy -------------------------------------------------------------
    sess = {}      # cfg -> {session: values}   (VisDrone, seed 0)
    m1sess = {}    # x -> {session: values}     (COCO fp16)
    meta = {"board": set(), "trt": set(), "torch": set()}
    m1board = set()
    build = {}     # cfg -> counts, n_layers
    csvp = board / "efficiency.csv"
    if csvp.exists():
        grouped = {}
        for r in csv.DictReader(open(csvp, newline="")):
            if r["run_type"] != "final" or r["dry_run"] != "False":
                continue
            if r.get("telemetry_warnings", "").strip():
                print(f"ignore warned row {r['model']} {r['session']} attempt {r.get('attempt')}: {r['telemetry_warnings']}")
                continue
            grouped.setdefault((r["model"], r["session"]), []).append(r)
        for (stem, session), rows in sorted(grouped.items()):
            last = max(int(r.get("attempt") or 1) for r in rows)      # retry policy: last clean attempt
            rows = [r for r in rows if int(r.get("attempt") or 1) == last]
            info = parse_stem(stem)
            if not info:
                print(f"skip engine {stem}: name does not follow the contract")
                continue
            vals = session_values(board, rows)
            for k, col in (("board", "board"), ("trt", "tensorrt"), ("torch", "torch")):
                meta[k] |= {r[col] for r in rows if r[col]}
            if info["coco"]:
                if info["cfg"] and info["cfg"].endswith("fp16"):
                    m1sess.setdefault(info["x"], {})[session] = vals
                    m1board |= {r["board"] for r in rows if r["board"]}
                continue
            if info["epochs"] != args.epochs or info["cfg"] is None or info["seed"] != 0:
                if info["seed"] != 0 and info["epochs"] == args.epochs:
                    pass   # other seeds only feed accuracy
                else:
                    print(f"skip engine {stem}: not a {args.epochs}-epoch seed-0 contract configuration")
                continue
            sess.setdefault(info["cfg"], {})[session] = vals
            if info["cfg"] not in build:
                bj = board / "engines" / f"{stem}.build.json"
                if bj.exists():
                    b = json.loads(bj.read_text())
                    build[info["cfg"]] = (b.get("layer_precision_counts") or {}, b.get("n_layers"),
                                          b.get("conv_layers") or {})
                else:
                    c = counts_of(rows[0].get("layer_precision_counts"))
                    build[info["cfg"]] = (c, sum(c.values()) or None, {})
    else:
        print(f"no board results at {csvp}")

    stat = {}
    for cfg, ss in sess.items():
        vs = list(ss.values())
        s = {"sessions": len(vs)}
        for k in ("p50", "p99", "mj", "net", "resize", "post"):
            s[k] = rng([v[k] for v in vs])
        stat[cfg] = s
        nums[f"{cfg}-sessions"] = str(len(vs))
        nums[f"{cfg}-p50"] = fmt(s["p50"][1], 1)
        nums[f"{cfg}-p99"] = fmt(s["p99"][1], 1)
        nums[f"{cfg}-p50spread"] = fmt(s["p50"][2] - s["p50"][0], 2)
        nums[f"{cfg}-p99spread"] = fmt(s["p99"][2] - s["p99"][0], 2)
        nums[f"{cfg}-mj"] = fmt(s["mj"][1], 0)
        nums[f"{cfg}-mjspread"] = fmt(s["mj"][2] - s["mj"][0], 0)
        nums[f"{cfg}-netms"] = fmt(s["net"][1], 1)
        nums[f"{cfg}-resizems"] = fmt(s["resize"][1], 1)
        nums[f"{cfg}-postms"] = fmt(s["post"][1], 1)
        if cfg in build and build[cfg][0]:
            c, n, conv = build[cfg]
            tot = sum(c.values())
            # build_engine.py (second round) counts a layer as INT8 if any input or output is INT8
            nums[f"{cfg}-int8share"] = fmt(100 * c.get("int8", 0) / tot, 0)
            nums[f"{cfg}-layers"] = str(n or tot)
            if conv.get("total"):
                nums[f"{cfg}-convint8"] = str(conv.get("int8", 0))
                nums[f"{cfg}-convtotal"] = str(conv["total"])
    if sess:
        idle = [v["idle_w"] for ss in sess.values() for v in ss.values()]
        nums["idle-w"] = fmt(statistics.median(idle), 2)
    if meta["board"]:
        nums["board"] = tex_escape(",".join(sorted(meta["board"])))
    if meta["trt"]:
        nums["trt"] = tex_escape(",".join(sorted(meta["trt"])))
    if meta["torch"]:
        nums["torch-board-full"] = tex_escape(",".join(sorted(meta["torch"])))
        nums["torch-board"] = tex_escape(",".join(sorted({t.split("+")[0] for t in meta["torch"]})))

    # ---- First round (COCO weights, one session) ---------------------------------------------
    for x, ss in m1sess.items():
        vs = list(ss.values())
        for k, nd in (("p50", 1), ("p99", 1), ("mj", 0)):
            nums[f"m1-{x}-fp16-{k}"] = fmt(statistics.median(v[k] for v in vs), nd)
    if m1board:
        nums["m1-board"] = tex_escape(",".join(sorted(m1board)))
    m1acc = m1_pt_accuracy(args)
    for x in "lm":
        if x in m1acc:
            nums[f"m1-{x}-map"] = fmt(m1acc[x]["map50_95"], 1)
            nums[f"m1-{x}-aps"] = fmt(m1acc[x]["ap_small"], 1)

    # ---- board-engine accuracy ---------------------------------------------------------------
    pdir = board / "predictions"
    bacc = {}   # cfg -> {seed: metrics}
    if pdir.is_dir():
        for p in sorted(pdir.glob("*.json")):
            if p.name.endswith((".meta.json", ".metrics.json")):
                continue
            info = parse_stem(p.stem)
            if not info or info["coco"] or info["cfg"] is None or info["epochs"] != args.epochs:
                print(f"skip predictions {p.name}")
                continue
            m = load_metrics_for(p, args, None)
            if m:
                bacc.setdefault(info["cfg"], {})[info["seed"]] = m
    aggr = {}
    for cfg, byseed in bacc.items():
        vals = {k: [m[col] for _, m in sorted(byseed.items())] for k, col in (("map", "map50_95"), ("map50", "map50"), ("aps", "ap_small"))}
        aggr[cfg] = vals
        nums[f"{cfg}-map"] = fmt(statistics.mean(vals["map"]), 1)
        nums[f"{cfg}-map50"] = fmt(statistics.mean(vals["map50"]), 1)
        nums[f"{cfg}-aps"] = fmt(statistics.mean(vals["aps"]), 1)
        nums[f"{cfg}-mapseeds"] = str(len(byseed))
        if len(byseed) == 2:
            nums[f"{cfg}-mapspread"] = fmt(abs(vals["map"][0] - vals["map"][1]), 1)
            nums[f"{cfg}-apsspread"] = fmt(abs(vals["aps"][0] - vals["aps"][1]), 1)

    # ---- PyTorch accuracy, training time, model cost -------------------------------------------
    pt = pt_accuracy(args, root)
    ptagg = {}
    for x in "nslmx":
        ms = [m for (xx, s), m in sorted(pt.items()) if xx == x]
        if not ms:
            continue
        ptagg[x] = {k: [m[col] for m in ms] for k, col in (("map", "map50_95"), ("map50", "map50"), ("aps", "ap_small"))}
        nums[f"{x}-pt-map"] = fmt(statistics.mean(ptagg[x]["map"]), 1)
        nums[f"{x}-pt-map50"] = fmt(statistics.mean(ptagg[x]["map50"]), 1)
        nums[f"{x}-pt-aps"] = fmt(statistics.mean(ptagg[x]["aps"]), 1)
        nums[f"{x}-pt-seeds"] = str(len(ms))
        if len(ms) == 2:
            nums[f"{x}-pt-mapspread"] = fmt(abs(ptagg[x]["map"][0] - ptagg[x]["map"][1]), 1)
            nums[f"{x}-pt-apsspread"] = fmt(abs(ptagg[x]["aps"][0] - ptagg[x]["aps"][1]), 1)
    for x, runs in train_times(args, root).items():
        nums[f"{x}-ep"] = str(runs[0][0])
        nums[f"{x}-epmin"] = fmt(statistics.mean(r[1] for r in runs), 1)
        nums[f"{x}-trainh"] = fmt(statistics.mean(r[2] for r in runs), 1)
    # training GPU, from the Colab jobs' environment records (env_<tag>_e<epochs>_<sizes>[_s<seeds>].txt)
    gpus = set()
    for d in args.colab_dirs:
        for f in Path(d).glob(f"env_*_e{args.epochs}_*.txt"):
            m = re.search(r"\bgpu (.+?) ultralytics\b", f.read_text(encoding="utf-8", errors="replace"))
            if m:
                gpus.add(m.group(1).strip())
    batches = set()
    for f in Path(args.runs_dir).glob(f"*_vd_e{args.epochs}_s*/args.yaml"):
        m = re.search(r"^batch:\s*(\d+)\s*$", f.read_text(encoding="utf-8", errors="replace"), re.M)
        if m:
            batches.add(m.group(1))
    if len(batches) == 1:
        nums["train-batch"] = batches.pop()
    elif batches:
        print(f"training used more than one batch size: {sorted(batches)}; train-batch not written")
    if len(gpus) == 1:
        nums["train-gpu"] = gpus.pop().replace("_", r"\_")
    elif gpus:
        print(f"training ran on more than one GPU type: {sorted(gpus)}; train-gpu not written")
    cost = model_cost(args)
    for x, (pm, gm, src) in cost.items():
        nums[f"{x}-params"], nums[f"{x}-gmacs"], nums[f"{x}-costsrc"] = fmt(pm, 1), fmt(gm, 1), src
    nums.update(int8_diag_keys(root, args.epochs))   # laptop INT8 diagnostics: sw-*, lv-*

    # ---- derived -------------------------------------------------------------------------------
    rd = lambda c, k: round(float(nums[f"{c}-{k}"]), 1) if f"{c}-{k}" in nums else None
    for k in ("map", "aps"):
        a, b, c = rd("l-fp16", k), rd("m-fp16", k), rd("l-int8", k)
        if a is not None and b is not None:
            nums[f"gap-lm-{k}"] = fmt(a - b, 1)
        if c is not None and b is not None:
            nums[f"d-lint8-mfp16-{k}"] = fmt(c - b, 1)
    p99 = {c: s["p99"][1] for c, s in stat.items()}
    for key, num, den in (("r-lfp16-lint8-p99", "l-fp16", "l-int8"), ("r-mfp16-mint8-p99", "m-fp16", "m-int8"),
                          ("r-lfp16-mfp16-p99", "l-fp16", "m-fp16")):
        if num in p99 and den in p99:
            nums[key] = fmt(p99[num] / p99[den], 2)
    if "m-fp16" in p99:
        nums["mfp16-margin"] = fmt(TARGET_MS - p99["m-fp16"], 1)
    nums["target-ms"] = fmt(TARGET_MS, 1)
    r1 = lambda k: round(float(nums[k]), 1) if k in nums else None
    for k in ("map", "aps"):
        a, b = r1(f"m1-l-{k}"), r1(f"m1-m-{k}")
        if a is not None and b is not None:
            nums[f"m1-gap-lm-{k}"] = fmt(a - b, 1)
        a, b = rd("l-int8", k), rd("l-fp16", k)
        if a is not None and b is not None:
            nums[f"d-l-int8-{k}"] = fmt(a - b, 1)
    for c in "ml":
        if f"{c}-fp16-p99" in nums and f"m1-{c}-fp16-p99" in nums:
            nums[f"d-m1-{c}fp16-p99"] = fmt(float(nums[f"{c}-fp16-p99"]) - float(nums[f"m1-{c}-fp16-p99"]), 1)

    # ---- table ---------------------------------------------------------------------------------
    def g(cfg, k, suffix=""):
        return nums.get(f"{cfg}-{k}", "TBD") + suffix
    cfgs = [c for c in ORDER if c in stat or c in bacc] + sorted(c for c in set(stat) | set(bacc) if c not in ORDER)
    L = [f"Second-round results. VisDrone {args.epochs}-epoch weights, 1024 x 576 input, board " + nums.get("board", "TBD").replace("\\_", "_")
         + ", TensorRT " + nums.get("trt", "TBD") + f". Latency is the whole path (resize, network, post), batch 1; P50/P99 are medians of "
         "per-session values, the range is max - min across sessions; energy is net of idle power. Accuracy: board engine on all 548 "
         "validation images, mean over the seeds measured; TBD = not measured yet.", "",
         "| Configuration | mAP50-95 (%) | AP_small (%) | P50 (ms) | P99 (ms) | P99 range (ms) | Energy (mJ/frame) | Energy range (mJ) "
         "| INT8 layers (%) | Params (M) | GMACs | Sessions | Seeds |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    if not cfgs:
        L.append("| (no second-round board rows yet) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |")
    for c in cfgs:
        x, kind = c.split("-")
        name = f"yolo26{x} {LABEL[kind]}" + (" (baseline)" if c == "m-fp16" else " (M0)" if c == "l-fp16" else "")
        L.append(f"| {name} | {g(c,'map')} | {g(c,'aps')} | {g(c,'p50')} | {g(c,'p99')} | {g(c,'p99spread')} | {g(c,'mj')} | "
                 f"{g(c,'mjspread')} | {g(c,'int8share')} | {g(x,'params')} | {g(x,'gmacs')} | {g(c,'sessions')} | {g(c,'mapseeds')} |")
    cs = {nums.get(f"{x}-costsrc") for x in "nslm" if f"{x}-costsrc" in nums}
    if cs:
        L += ["", "Parameters and GMACs (1 MAC = 2 FLOPs) are counted on the deployed ONNX graph by count_macs.py; source weights: "
              + ", ".join(f"{x}: {'VisDrone 10-class' if nums[f'{x}-costsrc'] == 'vd' else 'COCO 80-class stand-in'}" for x in "nslm" if f"{x}-costsrc" in nums) + "."]
    if ptagg:
        L += ["", "PyTorch (Colab, FP32/AMP) accuracy of the fine-tuned weights, mean over seeds, spread = |seed 0 - seed 1|:", "",
              "| Model | Epochs | mAP50-95 (%) | AP_small (%) | mAP50-95 spread (points) | Seeds | Min/epoch | Hours/run |", "|---|---|---|---|---|---|---|---|"]
        for x in "nsmlx":
            if f"{x}-pt-map" in nums:
                L.append(f"| yolo26{x} | {args.epochs} | {g(x,'pt-map')} | {g(x,'pt-aps')} | {g(x,'pt-mapspread')} | {g(x,'pt-seeds')} | {g(x,'epmin')} | {g(x,'trainh')} |")
    m1x = [x for x in "nsml" if f"m1-{x}-fp16-p99" in nums]
    if m1x:
        L += ["", "First-round preliminary rows (COCO-weight engines, one session; accuracy: 5-epoch PyTorch):", "",
              "| Model | P50 (ms) | P99 (ms) | Energy (mJ/frame) | mAP50-95 (%) | AP_small (%) |", "|---|---|---|---|---|---|"]
        for x in m1x:
            L.append(f"| yolo26{x} FP16 | {nums[f'm1-{x}-fp16-p50']} | {nums[f'm1-{x}-fp16-p99']} | {nums[f'm1-{x}-fp16-mj']} | "
                     f"{nums.get(f'm1-{x}-map', 'n/a')} | {nums.get(f'm1-{x}-aps', 'n/a')} |")
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text("\n".join(L) + "\n", encoding="utf-8")

    minus = lambda v: re.sub(r"^-(?=\d)", r"\\ensuremath{-}", v)   # a typeset minus, not a hyphen
    tex = [f"\\expandafter\\def\\csname num@{k}\\endcsname{{{minus(v)}}}" for k, v in sorted(nums.items())]
    Path(args.out_tex).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_tex).write_text("\n".join(tex) + "\n")
    print("\n".join(L))
    print(f"\nwrote {args.out_tex} ({len(nums)} keys) and {args.out_md}")

    if not args.no_figures:
        make_figures(args, stat, bacc, aggr, m1sess, m1acc)


# ---- figures ---------------------------------------------------------------------------------
FAMILY = {"m": "#257de0", "l": "#f47230", "s": "#6b6b6b", "n": "#9a9a9a", "x": "#6a4ce2"}
MARK = {"fp16": "o", "int8": "s", "int8cls": "D", "int8s8": "^"}


def place_labels(fig, ax, texts):
    """Direct labels: first free spot among right/left/above/below of the marker (no overlap with markers or other labels)."""
    fig.tight_layout(pad=0.3)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    taken = [ax.transData.transform((x, y)) for _, x, y in texts]
    boxes = [(px - 6, py - 6, px + 6, py + 6) for px, py in taken]   # marker footprints, pixels
    for name, x, y in texts:
        for dx, dy, ha, va in ((6, 3, "left", "bottom"), (6, -3, "left", "top"), (-6, 3, "right", "bottom"), (-6, -3, "right", "top"),
                               (0, 7, "center", "bottom"), (0, -7, "center", "top")):
            t = ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha, va=va, zorder=4)
            bb = t.get_window_extent(rend)
            axbb = ax.get_window_extent(rend)
            hit = any(bb.x0 < b[2] and bb.x1 > b[0] and bb.y0 < b[3] and bb.y1 > b[1] for b in boxes)
            if not hit and axbb.x0 <= bb.x0 and bb.x1 <= axbb.x1 and axbb.y0 <= bb.y0 and bb.y1 <= axbb.y1:
                boxes.append((bb.x0, bb.y0, bb.x1, bb.y1))
                break
            t.remove()
        else:
            ax.annotate(name, (x, y), xytext=(6, 3), textcoords="offset points", fontsize=7)


def make_figures(args, stat, bacc, aggr, m1sess, m1acc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    pts = {}   # cfg -> dict(x lat triple, y acc triple, energy triple)
    for cfg in stat:
        if cfg in aggr:
            a = aggr[cfg]["map"]
            pts[cfg] = {"p99": stat[cfg]["p99"], "mj": stat[cfg]["mj"], "acc": (min(a), statistics.mean(a), max(a))}
    prelim = not pts
    if prelim:
        for x in "nslm":
            if x in m1sess and x in m1acc:
                vs = list(m1sess[x].values())
                r = lambda k: rng([v[k] for v in vs])
                a = m1acc[x]["map50_95"]
                pts[f"{x}-fp16"] = {"p99": r("p99"), "mj": r("mj"), "acc": (a, a, a)}
    if not pts:
        print("no points to plot yet")
        return
    Path(args.fig_dir).mkdir(parents=True, exist_ok=True)
    for name, key, xlabel in (("p99", "p99", "P99 latency, whole path (ms)"), ("energy", "mj", "Energy per frame, net of idle (mJ)")):
        fig, ax = plt.subplots(figsize=(3.5, 2.55))
        if key == "p99":
            lo_all = min(min(p["p99"][0] for p in pts.values()), TARGET_MS)
            hi_all = max(max(p["p99"][2] for p in pts.values()), TARGET_MS)
            span = hi_all - lo_all
            xl = (lo_all - 0.15 * span, hi_all + 0.15 * span)
            ax.set_xlim(*xl)
            ax.axvspan(xl[0], TARGET_MS, color="#e8e8e8", lw=0, zorder=0)
            ax.axvline(TARGET_MS, color="#333333", lw=0.9, ls="--", zorder=1)
            ax.text(TARGET_MS - 0.015 * span, 0.02, "inside target", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
                    fontsize=7, color="#333333")
            ax.text(TARGET_MS + 0.015 * span, 0.98, "33.3 ms", transform=ax.get_xaxis_transform(), ha="left", va="top",
                    fontsize=7, color="#333333", rotation=90)
        texts = []
        for i, (cfg, p) in enumerate(sorted(pts.items(), key=lambda t: ORDER.index(t[0]) if t[0] in ORDER else 99)):
            x, kind = cfg.split("-")
            lo, med, hi = p[key]
            alo, amed, ahi = p["acc"]
            ax.errorbar(med, amed, xerr=[[med - lo], [hi - med]], yerr=[[amed - alo], [ahi - amed]] if ahi > alo else None,
                        fmt=MARK[kind], color=FAMILY[x], mec="black", mew=0.5, ms=6, elinewidth=0.8, capsize=2, zorder=3)
            texts.append((cfg if not prelim else f"yolo26{x}", med, amed))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("mAP50-95 (%)")
        if key != "p99":
            ax.margins(x=0.15)
        ys = [v for p in pts.values() for v in p["acc"]]
        ax.set_ylim(min(ys) - 1.5, max(ys) + 1.5)
        place_labels(fig, ax, texts)
        ax.grid(color="#dddddd", lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        kinds = sorted({c.split("-")[1] for c in pts}, key=list(MARK).index)
        fams = sorted({c.split("-")[0] for c in pts}, key="mlsnx".index)
        h = [Line2D([], [], marker=MARK[k], ls="", color="#bbbbbb", mec="black", mew=0.5, ms=5, label=SHORT[k]) for k in kinds]
        h += [Line2D([], [], marker="o", ls="", color=FAMILY[f], mec="black", mew=0.5, ms=5, label=f"yolo26{f}") for f in fams]
        ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5, frameon=False, handletextpad=0.1,
                  columnspacing=0.6, handlelength=1.0, fontsize=6.5, borderaxespad=0.2, labelspacing=0.25)
        if prelim:
            ax.text(0.98, 0.03, "First-round preliminary values: COCO-weight\nlatency, 5-epoch PyTorch accuracy; one session,\none seed, so no ranges", transform=ax.transAxes,
                    fontsize=6.5, va="bottom", ha="right", style="italic")
        fig.tight_layout(pad=0.3)
        for ext in ("pdf", "png"):
            fig.savefig(Path(args.fig_dir) / f"tradeoff_m2_{name}.{ext}", dpi=200)
        plt.close(fig)
    print(f"wrote figures in {args.fig_dir}")


if __name__ == "__main__":
    main()
