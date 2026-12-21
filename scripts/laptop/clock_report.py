"""Clock of every timed window in a board results folder: which GPU/EMC/CPU clocks each measurement ran at.

Source: <board-dir>/power.log, the telemetry lines that PowerWindow.append_to wrote for every window
(to confirm the GPU clock in the power log for each window). Works for every run so far,
including the first two rounds, whose JSON records have no "clocks" field. When a run's JSON record has one
(recent bench_trt.py runs), it is compared with the power.log value.

GPU clock of an inference window = the median over its samples at >= 50% GPU load (clocks.py); idle windows sit at
the 305 MHz floor and are shown with --idle. Each session's reference is its first inference window (the canary
when there is one); a window more than --tol MHz from it is flagged. --cap flags windows above a cap (612 MHz is
the 15 W GPU cap; use 625 for margin).

  uv run --no-sync python scripts/laptop/clock_report.py                       # results/board
  uv run --no-sync python scripts/laptop/clock_report.py results_incoming/board --cap 625
  uv run --no-sync python scripts/laptop/clock_report.py --session M2S1 --idle --csv results/clocks.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "board"))
import clocks as clk  # noqa: E402


def regime(gpu):
    if gpu is None:
        return "?"
    return "15W cap" if gpu <= 625 else ("uncapped" if gpu > 700 else "between")


def json_clock(board, session, model, run_type, occurrence):
    """GPU MHz stored in the run's JSON record (None if the record or the field is missing)."""
    tag = f"{model}_{run_type}_{session}" + (f"_a{occurrence}" if occurrence > 1 else "")
    p = board / "runs" / f"{tag}.json"
    try:
        return json.loads(p.read_text())["clocks"]["inference"]["gpu_mhz_median"]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("board_dir", nargs="?", default=str(ROOT / "results" / "board"))
    ap.add_argument("--session", action="append", help="only these sessions (repeatable)")
    ap.add_argument("--idle", action="store_true", help="also list the idle windows")
    ap.add_argument("--tol", type=float, default=50, help="regime tolerance around the session reference (MHz)")
    ap.add_argument("--cap", type=float, default=None, help="flag inference windows above this GPU MHz")
    ap.add_argument("--loaded-pct", type=int, default=clk.LOADED_PCT)
    ap.add_argument("--csv", help="also write the table to this CSV")
    a = ap.parse_args()

    board = Path(a.board_dir)
    plog = board / "power.log"
    if not plog.exists():
        sys.exit(f"no {plog}")
    wins = [w for w in clk.read_windows(plog) if not a.session or w["session"] in a.session]
    if not wins:
        sys.exit("no windows found")

    rows, ref, flagged = [], {}, 0
    for w in wins:
        c = clk.summarize(w["lines"], a.loaded_pct)
        inf = w["interval"] == "inference"
        gpu = c["gpu_mhz_median"]
        flags = []
        if inf:
            if c["n_samples"] == 0 or gpu is None:
                flags.append("NO CLOCK")
            else:
                if w["session"] not in ref:
                    ref[w["session"]] = gpu
                    flags.append("ref")
                elif abs(gpu - ref[w["session"]]) > a.tol:
                    flags.append(f"OUT OF REGIME (ref {ref[w['session']]:.0f})")
                if a.cap is not None and gpu > a.cap:
                    flags.append(f"ABOVE CAP {a.cap:.0f}")
                if c["n_loaded"] < 0.5 * c["n_samples"]:
                    flags.append(f"few loaded samples")
            j = json_clock(board, w["session"], w["model"], w["run_type"], w["occurrence"])
            if j is not None and gpu is not None and abs(j - gpu) > 1:
                flags.append(f"JSON says {j:.0f}")
            flagged += any(f != "ref" for f in flags)
        if not inf and not a.idle:
            continue
        rows.append({"session": w["session"], "model": w["model"], "run_type": w["run_type"],
                     "attempt": w["occurrence"], "interval": w["interval"], "start": c["first_ts"],
                     "samples": c["n_samples"], "loaded": c["n_loaded"], "gpu_med": gpu,
                     "gpu_min": c["gpu_mhz_min"], "gpu_max": c["gpu_mhz_max"], "emc_med": c["emc_mhz_median"],
                     "cpu_max": c["cpu_max_mhz"], "regime": regime(gpu) if inf else "", "flags": "; ".join(flags)})

    f0 = lambda v: "?" if v is None else f"{v:.0f}"  # noqa: E731
    hdr = (f"{'session':17s} {'model':38s} {'type':6s} {'a':>1s} {'window':9s} {'start':19s} {'n':>4s} {'load':>4s} "
           f"{'GPU med':>7s} {'min':>5s} {'max':>5s} {'EMC':>5s} {'CPU max':>7s} {'regime':9s} flags")
    print(f"{plog}  (GPU = median over samples at >= {a.loaded_pct}% GPU load; MHz)")
    print(hdr)
    print("-" * len(hdr))
    last = None
    for r in rows:
        if last is not None and r["session"] != last:
            print()
        last = r["session"]
        print(f"{r['session']:17s} {r['model'][:38]:38s} {r['run_type']:6s} {r['attempt']:>1d} {r['interval']:9s} "
              f"{r['start'] or '?':19s} {r['samples']:>4d} {r['loaded']:>4d} {f0(r['gpu_med']):>7s} {f0(r['gpu_min']):>5s} "
              f"{f0(r['gpu_max']):>5s} {f0(r['emc_med']):>5s} {f0(r['cpu_max']):>7s} {r['regime']:9s} {r['flags']}")

    print("\nPer session (inference windows):")
    for s in dict.fromkeys(r["session"] for r in rows):
        g = [r["gpu_med"] for r in rows if r["session"] == s and r["interval"] == "inference" and r["gpu_med"] is not None]
        e = [r["emc_med"] for r in rows if r["session"] == s and r["interval"] == "inference" and r["emc_med"] is not None]
        cpu = [r["cpu_max"] for r in rows if r["session"] == s and r["cpu_max"] is not None]
        if g:
            print(f"  {s:17s} {len(g):2d} windows  GPU {min(g):.0f}-{max(g):.0f} MHz  EMC {f0(min(e) if e else None)}-"
                  f"{f0(max(e) if e else None)} MHz  CPU max {f0(max(cpu) if cpu else None)} MHz  -> {regime(max(g))}")
    print(f"\n{flagged} flagged inference window(s)" + (f" (tolerance {a.tol:.0f} MHz" +
          (f", cap {a.cap:.0f} MHz)" if a.cap is not None else ")")))

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
