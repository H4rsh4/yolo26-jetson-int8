"""Clocks from the board telemetry (tegrastats lines, as in /course-power.log and results/board/power.log).

Standard library only: imported by bench_trt.py on the board (inside lpcv) and by scripts/laptop/clock_report.py
on the laptop, and run by run_session.sh for the clock gate. Read-only: it never changes a clock.

A tegrastats line holds, among others:
    CPU [0%@1728,7%@729,...]  EMC_FREQ 3%@3199  GR3D_FREQ 99%@[1007]
GPU clock = the MHz in GR3D_FREQ's brackets (max over GPCs when there are several), GPU load = its percentage.
"Loaded" samples are those with GPU load >= LOADED_PCT; the clock of an inference window is the median over them
(the GPU idles at 305 MHz between frames and on the idle window, so all-sample medians mix the two).

  python3 scripts/board/clocks.py check --record results/board/runs/<tag>.json [--cap 625] [--ref 1007 --tol 50]
      prints one CLOCK line; exit 0 ok, 4 above the cap, 5 outside the regime, 6 clock unknown
  python3 scripts/board/clocks.py lines <file>      summary of every line in a file (a quick look at a log)
"""
import argparse
import json
import re
import statistics
import sys

LOADED_PCT = 50
CAP_15W_MHZ = 612          # Orin Nano 8 GB, 15 W mode: GPU max (nvpmodel); the first-round board ran at 609-612
GPU_RE = re.compile(r"GR3D_FREQ (\d+)%@\[([\d,]+)\]")
EMC_RE = re.compile(r"EMC_FREQ (\d+)%@(\d+)")
CPU_RE = re.compile(r"CPU \[([^\]]*)\]")
TS_RE = re.compile(r"^(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)")
HEADER_RE = re.compile(r"^# (\S+) (\S+) (\S+) (idle|inference): (\d+) samples, ([\d.]+) s, mean VDD_IN ([\d.]+) mW")


def parse_line(line):
    """One tegrastats line -> {ts, gpu_load, gpu_mhz, emc_load, emc_mhz, cpu_max_mhz}, or None if no GR3D field."""
    g = GPU_RE.search(line)
    if not g:
        return None
    rec = {"ts": None, "gpu_load": int(g.group(1)), "gpu_mhz": max(int(x) for x in g.group(2).split(",") if x),
           "emc_load": None, "emc_mhz": None, "cpu_max_mhz": None}
    t = TS_RE.match(line)
    if t:
        rec["ts"] = t.group(1)
    e = EMC_RE.search(line)
    if e:
        rec["emc_load"], rec["emc_mhz"] = int(e.group(1)), int(e.group(2))
    c = CPU_RE.search(line)
    if c:
        mhz = [int(x.split("@")[1]) for x in c.group(1).split(",") if "@" in x and x.split("@")[1].isdigit()]
        rec["cpu_max_mhz"] = max(mhz) if mhz else None
    return rec


def _med(v):
    return statistics.median(v) if v else None


def summarize(lines, loaded_pct=LOADED_PCT):
    """Clock summary of one telemetry window (an iterable of raw lines; '#' lines are skipped)."""
    recs = [r for r in (parse_line(x) for x in lines if x and not x.startswith("#")) if r]
    loaded = [r for r in recs if r["gpu_load"] >= loaded_pct]
    use = loaded or recs                       # an idle window has no loaded samples: summarize all of them
    gpu = [r["gpu_mhz"] for r in use]
    emc = [r["emc_mhz"] for r in use if r["emc_mhz"] is not None]
    cpu = [r["cpu_max_mhz"] for r in recs if r["cpu_max_mhz"] is not None]
    return {
        "n_samples": len(recs), "n_loaded": len(loaded), "loaded_pct": loaded_pct,
        "basis": "loaded" if loaded else "all",
        "gpu_load_median": _med([r["gpu_load"] for r in recs]),
        "gpu_mhz_median": _med(gpu), "gpu_mhz_min": min(gpu) if gpu else None, "gpu_mhz_max": max(gpu) if gpu else None,
        "emc_mhz_median": _med(emc), "emc_mhz_max": max(emc) if emc else None,
        "cpu_max_mhz": max(cpu) if cpu else None,
        "first_ts": recs[0]["ts"] if recs else None, "last_ts": recs[-1]["ts"] if recs else None,
    }


def read_windows(path):
    """Windows of a power.log written by PowerWindow.append_to: [{session, model, run_type, interval, n, duration_s,
    mean_mw, occurrence, lines}], in file order. occurrence counts repeats of the same label (attempt 1, 2, ...)."""
    out, cur, seen = [], None, {}
    with open(path, errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            h = HEADER_RE.match(line)
            if h:
                key = h.group(1, 2, 3, 4)
                seen[key] = seen.get(key, 0) + 1
                cur = {"session": h.group(1), "model": h.group(2), "run_type": h.group(3), "interval": h.group(4),
                       "n": int(h.group(5)), "duration_s": float(h.group(6)), "mean_mw": float(h.group(7)),
                       "occurrence": seen[key], "lines": []}
                out.append(cur)
            elif cur is not None and line and not line.startswith("#"):
                cur["lines"].append(line)
    return out


def verdict(gpu_mhz, cap=None, ref=None, tol=50):
    """(exit code, text) of the gate for one inference window's loaded GPU clock."""
    if gpu_mhz is None:
        return 6, "CLOCK UNKNOWN (no telemetry lines with a GR3D field)"
    if cap is not None and gpu_mhz > cap:
        return 4, f"ABOVE CAP ({gpu_mhz:.0f} > {cap:.0f} MHz)"
    if ref is not None and abs(gpu_mhz - ref) > tol:
        return 5, f"OUT OF REGIME ({gpu_mhz:.0f} vs reference {ref:.0f} +/- {tol:.0f} MHz)"
    return 0, "ok"


def _fmt(v):
    return "?" if v is None else f"{v:.0f}"


def describe(c):
    """One-line description of a summarize() result."""
    if not c or not c.get("n_samples"):
        return "no telemetry"
    return (f"GPU {_fmt(c['gpu_mhz_median'])} MHz ({_fmt(c['gpu_mhz_min'])}-{_fmt(c['gpu_mhz_max'])}, "
            f"{c['n_loaded']}/{c['n_samples']} samples at >= {c['loaded_pct']}% load)  "
            f"EMC {_fmt(c['emc_mhz_median'])} MHz  CPU max {_fmt(c['cpu_max_mhz'])} MHz")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ck = sub.add_parser("check", help="gate one run record (the JSON bench_trt.py wrote)")
    ck.add_argument("--record", required=True)
    ck.add_argument("--cap", type=float, default=None, help="cap mode: GPU MHz above this fails (exit 4)")
    ck.add_argument("--ref", type=float, default=None, help="regime mode: the reference GPU MHz")
    ck.add_argument("--tol", type=float, default=50)
    ck.add_argument("--print-gpu", action="store_true", help="print only the loaded GPU median (for the shell)")
    ln = sub.add_parser("lines", help="summary of every telemetry line in a file")
    ln.add_argument("file")
    ln.add_argument("--loaded-pct", type=int, default=LOADED_PCT)
    a = ap.parse_args()
    if a.cmd == "lines":
        with open(a.file, errors="replace") as f:
            print(describe(summarize(f.read().splitlines(), a.loaded_pct)))
        return 0
    try:
        rec = json.load(open(a.record))
    except (OSError, ValueError) as e:
        print(f"CLOCK UNKNOWN: cannot read {a.record}: {e}")
        return 6
    c = (rec.get("clocks") or {}).get("inference") or {}
    gpu = c.get("gpu_mhz_median")
    if a.print_gpu:
        print(_fmt(gpu) if gpu is not None else "")
        return 0 if gpu is not None else 6
    code, text = verdict(gpu, a.cap, a.ref, a.tol)
    model = (rec.get("row") or {}).get("model", "?")
    print(f"CLOCK {model}: {describe(c)} -> {text}")
    return code


if __name__ == "__main__":
    sys.exit(main())
