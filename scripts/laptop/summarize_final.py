"""Result numbers, tables and figures: three sessions at the 15 W cap (612 MHz), the clock of every
window, the same engines at boost clocks (1,005 MHz) side by side, and the paired bootstrap results.

  uv run --no-sync python scripts/laptop/summarize_final.py
  uv run --no-sync python scripts/laptop/summarize_final.py --sessions FS2 FS3 FS4 --old-sessions FS1 FS2 FS3 FS4
  uv run --no-sync python scripts/laptop/summarize_final.py --main-build m2 --sessions FS1 --old-sessions FS1   # before r612

Two builds of every VisDrone engine (plan 1f): "m2" (earlier builds using the original timing cache)
and "r612" (the _r612 twins, rebuilt at 612 MHz with a fresh cache). The main table comes from --main-build (default
r612) in --sessions; the old engines at 612 MHz (--old-sessions) give the build-clock table and the clock-effect table
(same old engines at boost clocks and at 612 MHz).

Writes results/numbers/numbers_final.tex (\\expandafter\\def\\csname num@<key>\\endcsname{<value>}, as numbers_m2.tex),
results/final_table.md and figures/tradeoff_final_{p99,energy}.{pdf,png}. summarize_m2.py holds the
second-round summary; this script imports its helpers. A missing required measurement stops the run.

Engine names (board): yolo26<x>_vd<E>s<S>[_<tag>][_r612]_576x1024[_qdq|_qdq-cls|_qdq-s8|_qdq-c19]_<fp16|int8>, tag in qat, ft.
Configurations (<cfg>): <x>-fp16, <x>-int8 (_qdq), <x>-int8cls (_qdq-cls, M1-C), <x>-int8s8, <x>-int8c19 (class branch
and module 19 in FP16), <x>-qat (QAT weights in the _qdq-cls graph), <x>-ft (FP16 after the same 5-epoch fine-tune
without quantizers: the equal-budget control). COCO engines yolo26<x>_576x1024_fp16 are the first round's; the m one is
the canary.

Latency and energy: seed-0 engines, run_type final, the last clean attempt per session (rows with telemetry
warnings are ignored), the median across sessions, range = max - min. GPU clock of a run = median over its
inference window's samples at >= 50 % GPU load, from <board-dir>/power.log (clocks.py), so it works for the boost-clock runs too.

Keys (final sessions unless marked):
  <cfg>-{p50,p99,p50spread,p99spread,mj,mjspread,sessions,netms,resizems,postms,gpumhz,int8share,layers,convint8,convtotal}
  m2-<cfg>-{p50,p99,mj,gpumhz,sessions}   ck-<cfg>-p99r ck-<cfg>-mjr (old engines: 612 MHz / boost, 2 dec)
  ob-<cfg>-{p50,p99,mj,gpumhz,sessions,map,aps}   the old (m2) build at 612 MHz, when the main build is r612
  bc-<cfg>-{p99d,p99r,mjd}  old build - main build (P99 ms 2 dec, ratio 3 dec, mJ)   bc-<cfg>-{pairp99d,pairs}
                            the same, as the median of within-session differences (sessions holding both builds)
  ra-<cfg>-{dmap,daps}      main build - old build accuracy (val, 2 dec)
  <cfg>-{map,map50,aps,mapspread,apsspread,mapseeds}   (board engines on the 548 val images, mean over seeds)
  <cfg>-{tdmap,tdmap50,tdaps,tdmapspread,tdseeds}  d-<cfg>-b-td{map,aps}   (main build on the 1,062 held-out
                            test-dev images, results/board/predictions_testdev/, data/visdrone_testdev_holdout1062_coco.json)
  canary-{p50,p99,p99spread,gpumhz,sessions} canary-p99-<session>  m1-m-fp16-p99 (Nov 5)  d-canary-m1-p99
  fs-{n,gpu-lo,gpu-hi,emc-lo,emc-hi,cpu-hi,dates}  m2-{gpu-lo,gpu-hi,emc-lo,emc-hi}
  target-ms  r-<cfg>-b-p99 (P99 / B's P99, 2 dec)  d-<cfg>-b-map d-<cfg>-b-aps (computed before rounding, B = m-fp16)
  bs-<name>-{d,lo,hi,p,sd,ds,los,his,ps,reps}  from results/bootstrap/<name>.json (bootstrap_ap.py --json); names
                            starting td- are on the held-out test-dev images
  plus summarize_m2's PyTorch, training-time, cost and laptop INT8-diagnostic keys (<x>-pt-*, <x>-params, sw-*, lv-*)
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "board"))
from common import ROOT as PROJECT  # noqa: E402
import summarize_m2 as m2  # noqa: E402
import clocks as clk  # noqa: E402

TARGET_MS = m2.TARGET_MS
STEM = re.compile(r"^yolo26([nslmx])(?:_vd(\d+)s(\d+)(?:_(qat|ft))?(_r612)?)?_(\d+x\d+)(_qdq-s8|_qdq-cls|_qdq-c19|_qdq)?_(fp16|int8)$")
HOLDOUT_GT = "data/visdrone_testdev_holdout1062_coco.json"
QKIND = {"_qdq": "int8", "_qdq-cls": "int8cls", "_qdq-s8": "int8s8", "_qdq-c19": "int8c19"}
ORDER = ["m-fp16", "m-ft", "m-int8", "m-int8cls", "m-qat", "l-fp16", "l-ft", "l-int8", "l-int8cls", "l-int8s8",
         "l-int8c19", "l-qat", "s-fp16", "n-fp16"]
NAME = {"m-fp16": "B", "m-ft": "B-FT", "m-int8": "B-Q", "m-int8cls": "B-Q-C", "m-qat": "B-QAT", "l-fp16": "M0",
        "l-ft": "M0-FT", "l-int8": "M1", "l-int8cls": "M1-C", "l-int8s8": "M1-S8", "l-int8c19": "M1-C19", "l-qat": "M1-QAT",
        "s-fp16": "S", "n-fp16": "N"}
LABEL = {"fp16": "FP16", "ft": "FP16, 5-epoch fine-tune", "int8": "INT8 (all convolutions)", "int8cls": "INT8, class branch FP16",
         "int8s8": "INT8, stride-8 branch FP16", "int8c19": "INT8, class branch and module 19 FP16",
         "qat": "QAT INT8, class branch FP16"}
MARK = {"fp16": "o", "ft": "o", "int8": "s", "int8cls": "D", "int8s8": "^", "int8c19": "v", "qat": "*"}


def parse_stem(stem):
    """-> dict(x, epochs, seed, cfg, coco), or None if the name does not follow the contract."""
    m = STEM.match(stem)
    if not m:
        return None
    x, ep, seed, tag, r612, _, q, prec = m.groups()
    d = {"x": x, "epochs": int(ep) if ep else None, "seed": int(seed) if seed else None, "cfg": None, "coco": ep is None,
         "build": "r612" if r612 else "m2"}
    if tag == "qat" and prec == "int8" and q == "_qdq-cls":
        d["cfg"] = f"{x}-qat"
    elif tag == "ft" and prec == "fp16" and not q:
        d["cfg"] = f"{x}-ft"
    elif tag is None and prec == "fp16" and not q:
        d["cfg"] = f"{x}-fp16"
    elif tag is None and prec == "int8" and q in QKIND:
        d["cfg"] = f"{x}-{QKIND[q]}"
    return d


def window_clocks(board):
    """{(session, model, run_type, occurrence): summary} for every inference window in power.log."""
    p = board / "power.log"
    out = {}
    if p.exists():
        for w in clk.read_windows(p):
            if w["interval"] == "inference":
                out[(w["session"], w["model"], w["run_type"], w["occurrence"])] = clk.summarize(w["lines"])
    return out


def collect(board, sessions, run_types, epochs, wclk, build_kind="m2"):
    """{cfg or 'canary' or 'coco-<x>': {session: values}} and build records, for the given sessions; VisDrone
    engines only of the given build ("m2" or "r612")."""
    grouped = {}
    for r in csv.DictReader(open(board / "efficiency.csv", newline="")):
        if r["session"] not in sessions or r["run_type"] not in run_types or r["dry_run"] != "False":
            continue
        grouped.setdefault((r["model"], r["session"], r["run_type"]), []).append(r)
    sess, build = {}, {}
    for (stem, session, rt), rows in sorted(grouped.items()):
        attempts = sorted(int(r.get("attempt") or 1) for r in rows)
        clean = [r for r in rows if not r.get("telemetry_warnings", "").strip()]
        if not clean:
            print(f"ignore {stem} {session} {rt}: every attempt has telemetry warnings")
            continue
        last = max(int(r.get("attempt") or 1) for r in clean)
        rows = [r for r in clean if int(r.get("attempt") or 1) == last]
        info = parse_stem(stem)
        if not info:
            print(f"skip engine {stem}: name does not follow the contract")
            continue
        vals = m2.session_values(board, rows)
        c = wclk.get((session, stem, rt, last)) or wclk.get((session, stem, rt, attempts.index(last) + 1))
        vals["gpu"] = c["gpu_mhz_median"] if c else None
        vals["emc"] = c["emc_mhz_median"] if c else None
        vals["cpu"] = c["cpu_max_mhz"] if c else None
        vals["date"] = rows[0]["started_at"][:10]
        if rt == "canary":
            key = "canary"
        elif info["coco"]:
            key = f"coco-{info['x']}"
        elif info["epochs"] == epochs and info["seed"] == 0 and info["cfg"] and info["build"] == build_kind:
            key = info["cfg"]
        else:
            continue
        sess.setdefault(key, {})[session] = vals
        if key not in build and not info["coco"]:
            bj = board / "engines" / f"{stem}.build.json"
            if bj.exists():
                b = json.loads(bj.read_text())
                build[key] = (b.get("layer_precision_counts") or {}, b.get("n_layers"), b.get("conv_layers") or {})
    return sess, build


def stats_of(ss):
    vs = list(ss.values())
    s = {"sessions": len(vs)}
    for k in ("p50", "p99", "mj", "net", "resize", "post"):
        s[k] = m2.rng([v[k] for v in vs])
    g = [v["gpu"] for v in vs if v["gpu"] is not None]
    s["gpu"] = statistics.median(g) if g else None
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(PROJECT))
    ap.add_argument("--board-dir")
    ap.add_argument("--sessions", nargs="+", default=["FS2", "FS3", "FS4"], help="sessions of the main table")
    ap.add_argument("--old-sessions", nargs="+", default=["FS1", "FS2", "FS3", "FS4"],
                    help="612 MHz sessions holding the old (m2) build: build-clock and clock-effect tables, canary")
    ap.add_argument("--main-build", choices=["r612", "m2"], default="r612")
    ap.add_argument("--m2-sessions", nargs="+", default=["M2S1", "M2S2", "M2NS"])
    ap.add_argument("--m1-session", default="S20261105-040456")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--diagnostics", type=Path)
    ap.add_argument("--bootstrap-dir")
    ap.add_argument("--out-tex")
    ap.add_argument("--out-md")
    ap.add_argument("--fig-dir")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    d = lambda v, rel: v or str(root / rel)  # noqa: E731
    board = Path(d(args.board_dir, "results/board"))
    args.bootstrap_dir = d(args.bootstrap_dir, "results/bootstrap")
    args.out_tex = d(args.out_tex, "results/numbers/numbers_final.tex")
    args.out_md = d(args.out_md, "results/final_table.md")
    args.fig_dir = d(args.fig_dir, "figures")
    # what summarize_m2's helpers expect on args
    args.pt_dirs = [str(root / "results/laptop/predictions"), str(root / "results/board/predictions")]
    args.colab_dirs = [str(root / "results/colab")]
    args.runs_dir = str(root / "runs/train")
    args.onnx_dir = str(root / "models/onnx")
    args.model_cost = str(root / "results/model_cost.csv")
    args.gt = str(root / "data/visdrone_val_coco.json")
    args.accuracy_csv = str(root / "results/accuracy.csv")
    nums = {}
    fmt = m2.fmt

    # ---- latency, energy, clocks -------------------------------------------------------------
    wclk = window_clocks(board)
    fsess, build = collect(board, set(args.sessions), {"final", "canary"}, args.epochs, wclk, args.main_build)
    osess, buildo = collect(board, set(args.old_sessions), {"final", "canary"}, args.epochs, wclk, "m2")
    m2sess, build2 = collect(board, set(args.m2_sessions), {"final"}, args.epochs, wclk, "m2")
    m1sess, _ = collect(board, {args.m1_session}, {"final"}, args.epochs, wclk)
    for b in (buildo, build2):
        for k, v in b.items():
            build.setdefault(k, v)
    stat = {c: stats_of(ss) for c, ss in fsess.items() if c != "canary" and not c.startswith("coco-")}
    stato = {c: stats_of(ss) for c, ss in osess.items() if c != "canary" and not c.startswith("coco-")}
    stat2 = {c: stats_of(ss) for c, ss in m2sess.items() if not c.startswith("coco-")}
    other = args.main_build != "m2"          # the old build is a separate set of rows (build-clock table)
    for cfg, s in stat.items():
        nums[f"{cfg}-sessions"] = str(s["sessions"])
        for k, nd in (("p50", 1), ("p99", 1), ("mj", 0)):
            nums[f"{cfg}-{k}"] = fmt(s[k][1], nd)
        nums[f"{cfg}-p50spread"] = fmt(s["p50"][2] - s["p50"][0], 2)
        nums[f"{cfg}-p99spread"] = fmt(s["p99"][2] - s["p99"][0], 2)
        nums[f"{cfg}-mjspread"] = fmt(s["mj"][2] - s["mj"][0], 1)
        for sid, vs in fsess[cfg].items():
            nums[f"{cfg}-{sid}-p99"] = fmt(vs["p99"], 2)
            nums[f"{cfg}-{sid}-mj"] = fmt(vs["mj"], 1)
        nums[f"{cfg}-worst-margin"] = fmt(TARGET_MS - s["p99"][2], 2)
        nums[f"{cfg}-netms"], nums[f"{cfg}-resizems"], nums[f"{cfg}-postms"] = (fmt(s[k][1], 1) for k in ("net", "resize", "post"))
        if s["gpu"] is not None:
            nums[f"{cfg}-gpumhz"] = fmt(s["gpu"], 0)
    for cfg, s in stat2.items():
        nums[f"m2-{cfg}-sessions"] = str(s["sessions"])
        for k, nd in (("p50", 1), ("p99", 1), ("mj", 0)):
            nums[f"m2-{cfg}-{k}"] = fmt(s[k][1], nd)
        if s["gpu"] is not None:
            nums[f"m2-{cfg}-gpumhz"] = fmt(s["gpu"], 0)
        if cfg in stato:                      # clock effect: the same (old) engines at 612 MHz / at boost clocks
            nums[f"ck-{cfg}-p99r"] = fmt(stato[cfg]["p99"][1] / s["p99"][1], 2)
            nums[f"ck-{cfg}-mjr"] = fmt(stato[cfg]["mj"][1] / s["mj"][1], 2)
    if other:
        for cfg, s in stato.items():
            nums[f"ob-{cfg}-sessions"] = str(s["sessions"])
            nums[f"ob-{cfg}-p99spread"] = fmt(s["p99"][2] - s["p99"][0], 2)
            for k, nd in (("p50", 1), ("p99", 1), ("mj", 0)):
                nums[f"ob-{cfg}-{k}"] = fmt(s[k][1], nd)
            if s["gpu"] is not None:
                nums[f"ob-{cfg}-gpumhz"] = fmt(s["gpu"], 0)
            if cfg in stat:
                nums[f"bc-{cfg}-p99d"] = fmt(s["p99"][1] - stat[cfg]["p99"][1], 2)
                nums[f"bc-{cfg}-p99r"] = fmt(s["p99"][1] / stat[cfg]["p99"][1], 3)
                nums[f"bc-{cfg}-mjd"] = fmt(s["mj"][1] - stat[cfg]["mj"][1], 0)
                pairs = [osess[cfg][sid]["p99"] - fsess[cfg][sid]["p99"] for sid in sorted(set(osess[cfg]) & set(fsess[cfg]))]
                if pairs:
                    nums[f"bc-{cfg}-pairp99d"] = fmt(statistics.median(pairs), 2)
                    nums[f"bc-{cfg}-pairs"] = str(len(pairs))
    for cfg, (c, n, conv) in build.items():
        if c:
            tot = sum(c.values())
            nums[f"{cfg}-int8share"] = fmt(100 * c.get("int8", 0) / tot, 0)
            nums[f"{cfg}-layers"] = str(n or tot)
            if conv.get("total"):
                nums[f"{cfg}-convint8"], nums[f"{cfg}-convtotal"] = str(conv.get("int8", 0)), str(conv["total"])
    canary = {**osess.get("canary", {}), **fsess.get("canary", {})}     # every 612 MHz session
    if canary:
        cs = stats_of(canary)
        nums["canary-sessions"] = str(cs["sessions"])
        nums["canary-p50"], nums["canary-p99"] = fmt(cs["p50"][1], 1), fmt(cs["p99"][1], 1)
        nums["canary-p99spread"] = fmt(cs["p99"][2] - cs["p99"][0], 2)
        if cs["gpu"] is not None:
            nums["canary-gpumhz"] = fmt(cs["gpu"], 0)
        for sid, v in canary.items():
            nums[f"canary-p99-{sid}"] = fmt(v["p99"], 1)
    if "coco-m" in m1sess:
        v = list(m1sess["coco-m"].values())[0]
        nums["m1-m-fp16-p99"], nums["m1-m-fp16-p50"] = fmt(v["p99"], 1), fmt(v["p50"], 1)
        if v["gpu"] is not None:
            nums["m1-gpumhz"] = fmt(v["gpu"], 0)
        if "canary-p99" in nums:
            nums["d-canary-m1-p99"] = fmt(float(nums["canary-p99"]) - float(nums["m1-m-fp16-p99"]), 1)
    for pre, sss in (("fs", (fsess, osess)), ("m2", (m2sess,))):
        vs = [v for ss in sss for c in ss.values() for v in c.values()]
        g = [v["gpu"] for v in vs if v["gpu"] is not None]
        e = [v["emc"] for v in vs if v["emc"] is not None]
        if g:
            nums[f"{pre}-gpu-lo"], nums[f"{pre}-gpu-hi"] = fmt(min(g), 0), fmt(max(g), 0)
        if e:
            nums[f"{pre}-emc-lo"], nums[f"{pre}-emc-hi"] = fmt(min(e), 0), fmt(max(e), 0)
        cpu = [v["cpu"] for v in vs if v["cpu"] is not None]
        if cpu:
            nums[f"{pre}-cpu-hi"] = fmt(max(cpu), 0)
        if pre == "fs":
            sids = sorted({s for c in fsess.values() for s in c})
            nums["fs-n"] = str(len(sids))
            nums["fs-dates"] = ", ".join(sorted({v["date"] for v in vs}))
    if stat:
        nums["idle-w"] = fmt(statistics.median(v["idle_w"] for c in stat for v in fsess[c].values()), 2)
        # Compare the same baseline engine within each session and keep drift runs out of the main table.
        drift, _ = collect(board, set(args.sessions), {"drift"}, args.epochs, wclk, args.main_build)
        base = fsess.get("m-fp16", {})
        for sid, run in drift.get("m-fp16", {}).items():
            if sid in base:
                nums[f"drift-{sid}"] = fmt(run["p99"] - base[sid]["p99"], 2)
        for cfg, (counts, total, _) in buildo.items():
            nums[f"old-{cfg}-nint"] = str(counts.get("int8", 0))
            nums[f"old-{cfg}-total"] = str(total)
        for cfg, (counts, _, _) in build.items():
            nums[f"{cfg}-nint"] = str(counts.get("int8", 0))

    # ---- board-engine accuracy -----------------------------------------------------------------
    bacc, bacco = {}, {}
    pdir = board / "predictions"
    for p in sorted(pdir.glob("*.json")) if pdir.is_dir() else []:
        if p.name.endswith((".meta.json", ".metrics.json")):
            continue
        info = parse_stem(p.stem)
        if not info or info["coco"] or info["cfg"] is None or info["epochs"] != args.epochs:
            continue
        if info["build"] != args.main_build and not other:
            continue
        mt = m2.load_metrics_for(p, args, None)
        if mt:
            (bacc if info["build"] == args.main_build else bacco).setdefault(info["cfg"], {})[info["seed"]] = mt
    for cfg, byseed in bacco.items():
        for k, col in (("map", "map50_95"), ("aps", "ap_small")):
            nums[f"ob-{cfg}-{k}"] = fmt(statistics.mean(mt[col] for mt in byseed.values()), 1)
            if cfg in bacc and set(bacc[cfg]) == set(byseed):
                nums[f"ra-{cfg}-d{k}"] = fmt(statistics.mean(mt[col] for mt in bacc[cfg].values())
                                             - statistics.mean(mt[col] for mt in byseed.values()), 2)
    # held-out test-dev (main build only; scored against the 1,062-image ground truth)
    tdacc = {}
    tdir = board / "predictions_testdev"
    for p in sorted(tdir.glob("*.json")) if tdir.is_dir() else []:
        if p.name.endswith((".meta.json", ".metrics.json")):
            continue
        info = parse_stem(p.stem)
        if not info or info["coco"] or info["cfg"] is None or info["epochs"] != args.epochs or info["build"] != args.main_build:
            continue
        mp = p.with_suffix(".metrics.json")
        if mp.exists():
            mt = json.loads(mp.read_text())
        elif args.no_score:
            continue
        else:
            import score
            print(f"scoring {p} (held-out test-dev)")
            mt = score.score_file(str(p), str(root / HOLDOUT_GT), label=f"testdev-holdout {p.stem}", csv_path=args.accuracy_csv)
        if mt.get("n_images") != 1062:
            print(f"skip {p.name}: scored on {mt.get('n_images')} images, not the 1,062 held-out ones")
            continue
        tdacc.setdefault(info["cfg"], {})[info["seed"]] = mt
    for cfg, byseed in tdacc.items():
        vals = {k: [mt[col] for _, mt in sorted(byseed.items())] for k, col in (("map", "map50_95"), ("map50", "map50"), ("aps", "ap_small"))}
        for k in ("map", "map50", "aps"):
            nums[f"{cfg}-td{k}"] = fmt(statistics.mean(vals[k]), 1)
        nums[f"{cfg}-tdseeds"] = str(len(byseed))
        if len(byseed) == 2:
            nums[f"{cfg}-tdmapspread"] = fmt(abs(vals["map"][0] - vals["map"][1]), 1)
    aggr = {}
    for cfg, byseed in bacc.items():
        vals = {k: [mt[col] for _, mt in sorted(byseed.items())] for k, col in (("map", "map50_95"), ("map50", "map50"), ("aps", "ap_small"))}
        aggr[cfg] = vals
        for k in ("map", "map50", "aps"):
            nums[f"{cfg}-{k}"] = fmt(statistics.mean(vals[k]), 1)
        for label in ("pedestrian", "people"):
            if all("ap_" + label in mt for mt in byseed.values()):
                nums[f"{cfg}-{label}"] = fmt(statistics.mean(mt["ap_" + label] for mt in byseed.values()), 1)
        nums[f"{cfg}-mapseeds"] = str(len(byseed))
        if len(byseed) == 2:
            nums[f"{cfg}-mapspread"] = fmt(abs(vals["map"][0] - vals["map"][1]), 1)
            nums[f"{cfg}-apsspread"] = fmt(abs(vals["aps"][0] - vals["aps"][1]), 1)

    # ---- PyTorch accuracy, training time, cost, laptop INT8 diagnostics (summarize_m2) ----------
    for x in "nslm":
        ms = [mt for (xx, s), mt in sorted(m2.pt_accuracy(args, root).items()) if xx == x]
        if ms:
            nums[f"{x}-pt-map"] = fmt(statistics.mean(mt["map50_95"] for mt in ms), 1)
            nums[f"{x}-pt-aps"] = fmt(statistics.mean(mt["ap_small"] for mt in ms), 1)
            nums[f"{x}-pt-seeds"] = str(len(ms))
    for x, (pm, gm, src) in m2.model_cost(args).items():
        nums[f"{x}-params"], nums[f"{x}-gmacs"], nums[f"{x}-costsrc"] = fmt(pm, 1), fmt(gm, 1), src
    nums.update(m2.int8_diag_keys(root, args.epochs))

    # Extra tables use the reported checkpoints, with elapsed training time from the final epoch.
    for x, times in m2.train_times(args, root).items():
        nums[f"{x}-run-min"] = fmt(statistics.mean(t[2] for t in times) * 60, 0)
    for x in "lm":
        for variant, mode in (("qat", "qat"), ("ft", "qat-none")):
            logs = sorted((root / "runs/qat").glob(f"{x}_{mode}_e5_lr1e-5_l4_s[01]/results.csv"))
            if len(logs) == 2:
                seconds = [float(list(csv.DictReader(p.open()))[-1]["time"]) for p in logs]
                nums[f"{x}-{variant}-minutes"] = fmt(statistics.mean(seconds)/60, 1)
                nums[f"{x}-{variant}-epoch"] = fmt(statistics.mean(seconds)/300, 1)
    diag = args.diagnostics or root / "results/final_diagnostics.csv"
    if diag.exists():
        for row in csv.DictReader(diag.open()):
            for kind in ("matched", "duplicate", "wrong_class", "unmatched"):
                nums[f"det-{row['row']}-{row['seed']}-{kind}"] = f"{int(row[kind]):,}"
    for seed in (0, 1):
        sweep = root / f"results/int8_sweep_yolo26l_vd{args.epochs}s{seed}_576x1024_t3.csv"
        if sweep.exists():
            values = {r["variant"]: float(r["map50_95"]) for r in csv.DictReader(sweep.open())}
            for name in ("qdq-cls", "qdq-cs8", "qdq-head"):
                if name in values:
                    nums[f"extra-{name}-{seed}"] = fmt(values[name], 2)

    # ---- derived: against the baseline B (m-fp16) ------------------------------------------------
    nums["target-ms"] = fmt(TARGET_MS, 1)
    def rd(c, k):
        src = tdacc if k.startswith("td") else bacc
        col = "ap_small" if k.endswith("aps") else "map50_95"
        if c in src:
            return statistics.mean(mt[col] for mt in src[c].values())
    if "m-fp16" in stat:
        for cfg, s in stat.items():
            nums[f"r-{cfg}-b-p99"] = fmt(s["p99"][1] / stat["m-fp16"]["p99"][1], 2)
            nums[f"r-{cfg}-b-mj"] = fmt(s["mj"][1] / stat["m-fp16"]["mj"][1], 2)
    for cfg in set(stat) | set(bacc) | set(tdacc):
        for k in ("map", "aps", "tdmap", "tdaps"):
            a, b = rd(cfg, k), rd("m-fp16", k)
            if a is not None and b is not None and cfg != "m-fp16":
                nums[f"d-{cfg}-b-{k}"] = fmt(a - b, 1)

    # against M0 (l-fp16) for the yolo26l rows; ratios against the same model's FP16; budget margin; QAT recovery
    for cfg in set(stat) | set(bacc) | set(tdacc):
        x = cfg.split("-")[0]
        for k in ("map", "aps", "tdmap", "tdaps"):
            a, b = rd(cfg, k), rd(f"{x}-fp16", k)
            if a is not None and b is not None and cfg != f"{x}-fp16" and x == "l":
                nums[f"d-{cfg}-l-{k}"] = fmt(a - b, 1)
        if cfg in stat and f"{x}-fp16" in stat and cfg != f"{x}-fp16":
            for k, col in (("netr", "net"), ("p99r", "p99"), ("mjr", "mj")):
                nums[f"x-{cfg}-{k}"] = fmt(stat[f"{x}-fp16"][col][1] / stat[cfg][col][1], 2)
        if cfg in stat:
            nums[f"{cfg}-margin"] = fmt(TARGET_MS - stat[cfg]["p99"][1], 1)
    for x in "lm":
        for suf, src in (("", bacc), ("-td", tdacc)):
            q, f, p = (src.get(f"{x}-{c}") for c in ("qat", "ft", "int8cls"))
            if q and f and p:
                mean = lambda d: statistics.mean(mt["map50_95"] for mt in d.values())  # noqa: E731
                nums[f"rec-{x}-qat{suf}"] = fmt(100 * (mean(q) - mean(p)) / (mean(f) - mean(p)), 0)
    # M1-QAT against B-QAT (both QAT engines): accuracy differences and latency, energy ratios
    for x_, y_ in (("l-qat", "m-qat"),):
        for k in ("map", "aps", "tdmap", "tdaps"):
            if f"{x_}-{k}" in nums and f"{y_}-{k}" in nums:
                nums[f"d-{x_}-{y_}-{k}"] = fmt(rd(x_, k) - rd(y_, k), 1)
        if x_ in stat and y_ in stat:
            nums[f"r-{x_}-{y_}-p99"] = fmt(stat[x_]["p99"][1] / stat[y_]["p99"][1], 2)
            nums[f"r-{x_}-{y_}-mj"] = fmt(stat[x_]["mj"][1] / stat[y_]["mj"][1], 2)
    for cfg in ("m-fp16", "l-int8c19", "l-qat", "m-ft"):
        for key, src in (("val", bacc), ("td", tdacc)):
            if len(src.get(cfg, {})) == 2:
                scores = [src[cfg][i]["map50_95"] for i in (0, 1)]
                for i, score in enumerate(scores):
                    nums[f"{cfg}-{key}-s{i}"] = fmt(score, 2)
                nums[f"{cfg}-{key}-range"] = fmt(abs(scores[0] - scores[1]), 2)
    if "l-qat" in stat and "l-int8cls" in stat:
        nums["qat-ptq-p99-d"] = fmt(stat["l-qat"]["p99"][1] - stat["l-int8cls"]["p99"][1], 2)
    if "l-fp16" in bacc and "l-qat" in bacc:
        for key in ("map", "aps"):
            nums[f"qat-headroom-{key}"] = fmt(rd("l-qat", key) - rd("l-fp16", key) + 2.0, 2)
    if "l-fp16" in bacc:
        nums["floor-map"] = fmt(round(float(nums["l-fp16-map"]), 1) - 2.0, 1)
        nums["floor-aps"] = fmt(round(float(nums["l-fp16-aps"]), 1) - 2.0, 1)

    # ---- paired bootstrap ------------------------------------------------------------------------
    for p in sorted(Path(args.bootstrap_dir).glob("*.json")) if Path(args.bootstrap_dir).is_dir() else []:
        r = json.loads(p.read_text())
        n = p.stem
        nums[f"bs-{n}-reps"] = str(r["reps"])
        for k, suf in (("all", ""), ("small", "s")):
            nums[f"bs-{n}-d{suf}"] = fmt(r[k]["diff"], 2)
            nums[f"bs-{n}-lo{suf}"], nums[f"bs-{n}-hi{suf}"] = fmt(r[k]["ci95"][0], 2), fmt(r[k]["ci95"][1], 2)
            nums[f"bs-{n}-p{suf}"] = fmt(r[k]["p_gt0"], 3)
            nums[f"bs-{n}-sd{suf}"] = fmt(r[k]["sd"], 2)

    # ---- tables ------------------------------------------------------------------------------------
    g = lambda c, k: nums.get(f"{c}-{k}", "TBD")  # noqa: E731
    cfgs = [c for c in ORDER if c in stat or c in bacc]
    bname = {"r612": "rebuilt at 612 MHz (_r612, fresh timing cache)", "m2": "earlier builds using the original cache"}
    td = bool(tdacc)
    def spread(cfg, prefix=""):
        return "-" if g(cfg, "tdseeds" if prefix else "mapseeds") == "1" else g(cfg, prefix + "mapspread")
    L = [f"Final results. VisDrone {args.epochs}-epoch weights, 1024 x 576 input, engines {bname[args.main_build]}, "
         f"sessions {' '.join(args.sessions)} (GPU window medians {nums.get('fs-gpu-lo', '?')}-{nums.get('fs-gpu-hi', '?')} MHz). "
         "P50 and P99 are medians across sessions. Each range is the maximum minus the minimum. Energy excludes idle power. "
         "Validation accuracy is the mean over available seeds on all 548 images. A dash in the seed range column indicates one seed."
         + (" The td columns cover the 1,062 held-out test-dev images." if td else ""), "",
         "| Row | Configuration | mAP50-95 (%) | AP_S (%) | seed range (pts) |" + (" td mAP (%) | td AP_S (%) | td range (pts) |" if td else "")
         + " P50 (ms) | P50 range (ms) | P99 (ms) | P99 range (ms) | mJ/frame | range (mJ) | GPU MHz | INT8 layers % | P99 / B | Sessions | Seeds |",
         "|---|---|---|---|---|" + ("---|---|---|" if td else "") + "---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cfgs:
        x, kind = c.split("-")
        L.append(f"| {NAME.get(c, c)} | yolo26{x} {LABEL[kind]} | {g(c,'map')} | {g(c,'aps')} | {spread(c)} | "
                 + (f"{g(c,'tdmap')} | {g(c,'tdaps')} | {spread(c, 'td')} | " if td else "")
                 + f"{g(c,'p50')} | {g(c,'p50spread')} | {g(c,'p99')} | {g(c,'p99spread')} | {g(c,'mj')} | {g(c,'mjspread')} | {g(c,'gpumhz')} | {g(c,'int8share')} | "
                 f"{g('r-' + c, 'b-p99')} | {g(c,'sessions')} | {g(c,'mapseeds')} |")
    if "canary-p99" in nums:
        reference = (f" The first measurement of this engine was {nums['m1-m-fp16-p99']} ms at {nums.get('m1-gpumhz', '?')} MHz."
                     if "m1-m-fp16-p99" in nums else "")
        L += ["", f"The COCO yolo26m FP16 canary had a median P99 of {nums['canary-p99']} ms (range {nums['canary-p99spread']} ms) "
              f"at {nums.get('canary-gpumhz', '?')} MHz over {nums['canary-sessions']} sessions." + reference]
    bc = [c for c in ORDER if other and c in stat and c in stato]
    if bc:
        previous = " ".join(sorted({sid for c in bc for sid in osess[c]}))
        L += ["", f"Both builds used the same graphs and weights and ran at 612 MHz. The earlier builds used the original cache "
              f"and ran in {previous}. The rebuilds used a fresh cache and ran in {' '.join(args.sessions)}. "
              "The paired value is the median difference across sessions that timed both builds. A single session is descriptive.", "",
              "| Row | P99 old (ms) | P99 r612 (ms) | old - r612 (ms) | paired (sessions) | mJ old | mJ r612 | val mAP old | val mAP r612 | r612 - old mAP | Sessions old |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in bc:
            pr = f"{g('bc-' + c, 'pairp99d')} ({g('bc-' + c, 'pairs')})" if f"bc-{c}-pairs" in nums else "-"
            L.append(f"| {NAME.get(c, c)} | {g('ob-' + c, 'p99')} | {g(c, 'p99')} | {g('bc-' + c, 'p99d')} | {pr} | {g('ob-' + c, 'mj')} | "
                     f"{g(c, 'mj')} | {g('ob-' + c, 'map')} | {g(c, 'map')} | {g('ra-' + c, 'dmap')} | {g('ob-' + c, 'sessions')} |")
    both = [c for c in ORDER if c in stato and c in stat2]
    if both:
        old = (lambda c, k: g("ob-" + c, k)) if other else g
        L += ["", f"The same engines ran earlier at boost clocks ({' '.join(args.m2_sessions)}, GPU "
              f"{nums.get('m2-gpu-lo', '?')}-{nums.get('m2-gpu-hi', '?')} MHz) and at the 15 W cap ({' '.join(args.old_sessions)}).", "",
              "| Row | P99 boost (ms) | P99 612 MHz (ms) | ratio | mJ boost | mJ 612 MHz | ratio | GPU MHz boost | GPU MHz 612 |", "|---|---|---|---|---|---|---|---|---|"]
        for c in both:
            L.append(f"| {NAME.get(c, c)} | {g('m2-' + c, 'p99')} | {old(c, 'p99')} | {g('ck-' + c, 'p99r')} | {g('m2-' + c, 'mj')} | {old(c, 'mj')} | "
                     f"{g('ck-' + c, 'mjr')} | {g('m2-' + c, 'gpumhz')} | {old(c, 'gpumhz')} |")
    bs = sorted(k[3:-5] for k in nums if k.startswith("bs-") and k.endswith("-reps"))   # bs-<name>-reps; names hold hyphens
    for title, names in (("the 548 val images", [n for n in bs if not n.startswith("td-")]),
                         ("the 1,062 held-out test-dev images", [n for n in bs if n.startswith("td-")])):
        if not names:
            continue
        L += ["", f"Paired bootstrap over {title} (A - B, mean over seeds, 95% percentile interval).", "",
              "| Comparison | mAP50-95 diff | 95 % CI | P(A > B) | AP_S diff | 95 % CI | Resamples |", "|---|---|---|---|---|---|---|"]
        for n in names:
            L.append(f"| {n} | {g('bs-' + n, 'd')} | [{g('bs-' + n, 'lo')}, {g('bs-' + n, 'hi')}] | {g('bs-' + n, 'p')} | "
                     f"{g('bs-' + n, 'ds')} | [{g('bs-' + n, 'los')}, {g('bs-' + n, 'his')}] | {g('bs-' + n, 'reps')} |")
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text("\n".join(L) + "\n", encoding="utf-8")
    for k, v in list(nums.items()):          # no negative zero ("-0", "-0.0", "-0.00")
        if re.fullmatch(r"-0(\.0+)?", v):
            nums[k] = v[1:]
    minus = lambda v: re.sub(r"^-(?=\d)", r"\\ensuremath{-}", v)  # noqa: E731
    tex = [f"\\expandafter\\def\\csname num@{k}\\endcsname{{{minus(m2.tex_escape(v) if k == 'fs-dates' else v)}}}" for k, v in sorted(nums.items())]
    Path(args.out_tex).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_tex).write_text("\n".join(tex) + "\n")
    print("\n".join(L))
    print(f"\nwrote {args.out_tex} ({len(nums)} keys) and {args.out_md}")
    if not args.no_figures and stat and aggr:
        make_figures(args, stat, aggr)


def place_labels(fig, ax, texts, avoid=()):
    """Direct labels as in summarize_m2.place_labels, with farther positions (and a thin leader line) for crowded
    points, so that no label overlaps a marker or another label."""
    fig.tight_layout(pad=0.3)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    taken = [ax.transData.transform((x, y)) for _, x, y in texts]
    boxes = [(px - 9, py - 9, px + 9, py + 9) for px, py in taken]
    for a in avoid:                      # other axes (the inset) and the zoom box: no label on them
        bb = a.get_tightbbox(rend) if hasattr(a, "get_tightbbox") else a
        boxes.append((bb.x0 - 3, bb.y0 - 3, bb.x1 + 3, bb.y1 + 3))
    near = [(6, 3, "left", "bottom"), (6, -3, "left", "top"), (-6, 3, "right", "bottom"), (-6, -3, "right", "top"),
            (0, 7, "center", "bottom"), (0, -7, "center", "top")]
    far = [(d * sx, d * sy, "left" if sx > 0 else "right", "bottom" if sy > 0 else "top")
           for d in (12, 18, 24) for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
    order = sorted(range(len(texts)), key=lambda i: -sum(abs(taken[i][0] - q[0]) + abs(taken[i][1] - q[1]) < 40 for q in taken))
    for i in order:
        name, x, y = texts[i]
        placed = False
        for k, (dx, dy, ha, va) in enumerate(near + far):
            kw = {} if k < len(near) else {"arrowprops": dict(arrowstyle="-", lw=0.4, color="#666666", shrinkA=0, shrinkB=3)}
            t = ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, ha=ha, va=va, zorder=4, **kw)
            bb = t.get_window_extent(rend)
            axbb = ax.get_window_extent(rend)
            hit = any(bb.x0 < b_[2] and bb.x1 > b_[0] and bb.y0 < b_[3] and bb.y1 > b_[1] for j, b_ in enumerate(boxes) if j != i)
            if os.environ.get("DEBUG_LABELS") and name in os.environ["DEBUG_LABELS"].split(","):
                print(name, (dx, dy), [round(v) for v in (bb.x0, bb.y0, bb.x1, bb.y1)], "hit" if hit else "free",
                      "boxes:", [tuple(round(v) for v in b_) for b_ in boxes[len(texts):]])
            if not hit and axbb.x0 <= bb.x0 and bb.x1 <= axbb.x1 and axbb.y0 <= bb.y0 and bb.y1 <= axbb.y1:
                boxes.append((bb.x0, bb.y0, bb.x1, bb.y1))
                placed = True
                break
            t.remove()
        if not placed:
            ax.annotate(name, (x, y), xytext=(6, 3), textcoords="offset points", fontsize=8)


def make_figures(args, stat, aggr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    pts = {c: {"p99": stat[c]["p99"], "mj": stat[c]["mj"], "acc": (min(aggr[c]["map"]), statistics.mean(aggr[c]["map"]), max(aggr[c]["map"]))}
           for c in ORDER if c in stat and c in aggr}
    if not pts:
        return
    Path(args.fig_dir).mkdir(parents=True, exist_ok=True)
    for name, key, xlabel in (("p99", "p99", "P99 latency, whole path (ms)"), ("energy", "mj", "Energy per frame, net of idle (mJ)")):
        fig, ax = plt.subplots(figsize=(3.5, 3.2))   # printed at 1:1 (\columnwidth): every text >= 8 pt, the caption size
        floor = statistics.mean(aggr["l-fp16"]["map"]) - 2.0 if "l-fp16" in aggr else None
        ys = [v for p in pts.values() for v in p["acc"]]
        yl = (min(ys) - 1.0, max(ys) + 1.0)
        if key == "p99":
            lo = min(min(p["p99"][0] for p in pts.values()), TARGET_MS)
            hi = max(max(p["p99"][2] for p in pts.values()), TARGET_MS)
            span = hi - lo
            xl = (lo - 0.1 * span, hi + 0.1 * span)
            ax.set_xlim(*xl)
            if floor is not None:      # region meeting both the budget and the accuracy floor (M0 - 2.0)
                ax.fill_between([xl[0], TARGET_MS], floor, yl[1], color="#e4efe4", lw=0, zorder=0)
            else:
                ax.axvspan(xl[0], TARGET_MS, color="#e8e8e8", lw=0, zorder=0)
            ax.axvline(TARGET_MS, color="#333333", lw=0.9, ls="--", zorder=1)
            ax.text(TARGET_MS + 0.015 * span, 0.98, f"{TARGET_MS:.1f} ms", transform=ax.get_xaxis_transform(), ha="left", va="top",
                    fontsize=8, color="#333333", rotation=90)
        texts, ztexts = [], []
        # dense cluster of the deciding rows: drawn again, larger, in an inset in the empty lower right
        zoom = {"p99": (26.9, 32.0), "mj": (154.0, 182.0)}[key]
        zy = (32.9, 35.4)
        inz = lambda med, amed: zoom[0] <= med <= zoom[1] and zy[0] <= amed <= zy[1]  # noqa: E731
        axins = ax.inset_axes([0.655, 0.115, 0.325, 0.43]) if any(inz(p[key][1], p["acc"][1]) for p in pts.values()) else None
        for c, p in pts.items():
            x, kind = c.split("-")
            lo_, med, hi_ = p[key]
            alo, amed, ahi = p["acc"]
            for a in (ax, axins) if (axins is not None and inz(med, amed)) else (ax,):
                a.errorbar(med, amed, xerr=[[med - lo_], [hi_ - med]], yerr=[[amed - alo], [ahi - amed]] if ahi > alo else None,
                           fmt=MARK[kind], color=m2.FAMILY[x], mec="black", mew=0.5, ms=7 if kind == "qat" else 5.5,
                           mfc="white" if kind == "ft" else m2.FAMILY[x], elinewidth=0.8, capsize=2, zorder=3)
            (ztexts if (axins is not None and inz(med, amed)) else texts).append((NAME[c], med, amed))
        if axins is not None:
            axins.set_facecolor("white")
            axins.patch.set_alpha(1.0)
            axins.set_zorder(10)
            axins.set_xlim(*zoom)
            axins.set_ylim(*zy)
            axins.tick_params(labelsize=8, length=2)
            if key == "p99":
                from matplotlib.ticker import MultipleLocator
                axins.xaxis.set_major_locator(MultipleLocator(2))
            for lab in axins.get_xticklabels() + axins.get_yticklabels():   # the main axes' lines pass behind them
                lab.set_bbox(dict(fc="white", ec="none", pad=0.3))
            axins.grid(color="#dddddd", lw=0.4, zorder=0)
            axins.set_axisbelow(True)
            if key == "p99" and zoom[0] <= TARGET_MS <= zoom[1]:
                axins.axvline(TARGET_MS, color="#333333", lw=0.9, ls="--", zorder=1)
            ax.indicate_inset_zoom(axins, edgecolor="#777777", lw=0.6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("mAP50-95 (%)")
        if key != "p99":
            ax.margins(x=0.15)
        ax.set_ylim(*yl)
        if floor is not None:
            ax.axhline(floor, color="#555555", lw=0.7, ls=":", zorder=1)
            ax.text(0.01, floor, "floor (M0 $-$ 2.0)", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                    fontsize=8, color="#555555")
        avoid = []
        if axins is not None:
            avoid.append(axins)
            fig.tight_layout(pad=0.3)
            fig.canvas.draw()
            r0 = ax.transData.transform((zoom[0], zy[0]))
            r1 = ax.transData.transform((zoom[1], zy[1]))
            from matplotlib.transforms import Bbox
            avoid.append(Bbox([r0, r1]))
        place_labels(fig, ax, texts, avoid)
        if axins is not None:
            if floor is not None:
                axins.axhline(floor, color="#555555", lw=0.7, ls=":", zorder=1)
            place_labels(fig, axins, ztexts)
        ax.grid(color="#dddddd", lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        fams = sorted({c.split("-")[0] for c in pts}, key="mlsnx".index)
        h = [Line2D([], [], marker="o", ls="", color=m2.FAMILY[f], mec="black", mew=0.5, ms=5, label=f"yolo26{f}") for f in fams]
        ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, handletextpad=0.1,
                  columnspacing=0.8, fontsize=8, borderaxespad=0.2)
        fig.tight_layout(pad=0.3)
        for ext in ("pdf", "png"):
            fig.savefig(Path(args.fig_dir) / f"tradeoff_final_{name}.{ext}", dpi=200)
        plt.close(fig)
    print(f"wrote figures in {args.fig_dir}")


if __name__ == "__main__":
    main()
