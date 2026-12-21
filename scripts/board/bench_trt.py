"""Latency and energy of one TensorRT engine over the whole per-frame path,
with a fixed measurement protocol. One engine per fresh process.
Run on the Jetson Orin Nano inside lpcv (15 W), with the board to yourself.

The timed path: a 1920 x 1080 RGB frame already in GPU
memory -> letterbox to 1024 x 576 on the GPU -> engine -> (300, 6) output
copied to the CPU -> boxes decoded on the CPU. No NMS (YOLO26 is end-to-end),
so the work per frame does not depend on the image content.

Order within a run:
  1. engine, frame and buffers
  2. 3 s settle, then a 10 s idle power window, before any inference
  3. 2 s duration-based warm-up of the full path
  4. 1,000 timed frames, each between two GPU synchronizations
  5. >= 20 s sustained energy loop of the full path, frames counted
  6. outside the measured regions: 300-frame time split (CUDA events)

  python3 scripts/board/bench_trt.py --preflight
  python3 scripts/board/bench_trt.py --engine engines/yolo26m_vd50s0_576x1024_fp16.engine --session M2S1
  python3 scripts/board/bench_trt.py --engine ... --dry-run          # short, writes results_dryrun/
(Normally called by run_session.sh, which passes --session and --board.)

Each run appends one row to <out>/efficiency.csv and two to
<out>/energy_windows.csv, the raw telemetry lines to <out>/power.log, raw
latencies to <out>/latency_raw/ and a JSON record to <out>/runs/.
The JSON record also holds the clocks of both windows ("clocks": GPU, EMC and
CPU MHz from the window's own telemetry lines, see clocks.py); efficiency.csv
keeps its original columns. <out>/.last_run names the JSON record of the
latest run (run_session.sh reads it for the clock gate).
"""
import argparse
import contextlib
import csv
import datetime
import glob
import json
import math
import os
import platform
import socket
import statistics
import sys
import time
import warnings
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import ROOT, CAM_H, CAM_W, load_rgb  # noqa: E402
import clocks as clk  # noqa: E402  (scripts/board/clocks.py, standard library only)

POWER_DIR_DEFAULT = "/course-data/assignment2"
FULL = {"settle_s": 3.0, "idle_s": 10.0, "warmup_s": 2.0, "n_timed": 1000, "energy_s": 20.0, "n_split": 300}
DRY = {"settle_s": 0.5, "idle_s": 2.0, "warmup_s": 0.5, "n_timed": 100, "energy_s": 3.0, "n_split": 50}
# Environment of the original measurements; a mismatch aborts a measurement run.
EXPECTED = {"torch": "2.8.0a0", "tensorrt": "10.11", "capability": "8.7", "power_mode": "15W"}


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def read_text(path):
    try:
        return Path(path).read_text(errors="replace").strip("\x00\n ")
    except Exception:
        return None


def environment():
    import tensorrt as trt
    l4t = read_text("/etc/nv_tegra_release")
    return {
        "container_hostname": socket.gethostname(),
        "device_model": read_text("/proc/device-tree/model"),
        "l4t_release": l4t.splitlines()[0] if l4t else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "tensorrt": trt.__version__,
        "cuda_torch": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "capability": "%d.%d" % torch.cuda.get_device_capability(0),
        "power_mode": os.environ.get("LPCV_POWER_MODE"),
        "batch": 1,
    }


def env_mismatches(env):
    return [f"{k}={env[k]!r} (expected {v!r})" for k, v in EXPECTED.items() if not str(env[k]).startswith(v)]


def sensors():
    out = {}
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        name, temp = read_text(f"{z}/type"), read_text(f"{z}/temp")
        if name and temp and temp.lstrip("-").isdigit():
            out[name] = int(temp) / 1000
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        for f in ("pwm1", "rpm", "fan1_input"):
            v = read_text(f"{h}/{f}")
            if v is not None:
                out[f"{read_text(f'{h}/name') or Path(h).name}.{f}"] = v
    return out


def compact(d):
    return ";".join(f"{k}={v}" for k, v in d.items())


def load_power_window(power_dir):
    """Import the canonical, unmodified power helper (never a local copy)."""
    sys.path.insert(0, power_dir)
    import power_window
    from power_window import PowerWindow
    src = Path(power_window.__file__).resolve()
    if src.parent != Path(power_dir).resolve():
        raise SystemExit(f"power_window imported from {src}, not from {power_dir}")
    return PowerWindow, str(src)


class NullWindow:
    """Stand-in for PowerWindow with --no-power (plumbing tests only)."""
    mean_mw, n_samples = float("nan"), 0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.duration_s = time.perf_counter() - self._t0
        return False

    def append_to(self, path, label):
        pass


@contextlib.contextmanager
def window(cls, caught_messages):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with cls() as w:
            yield w
    caught_messages.extend(f"{c.category.__name__}: {c.message}" for c in caught)


def latency_stats(lat, prefix="lat"):
    """Mean, std, P50 (median), nearest-rank P99, min, max."""
    s = sorted(lat)
    n = len(s)
    return {
        f"{prefix}_mean_ms": sum(s) / n,
        f"{prefix}_std_ms": statistics.stdev(s) if n > 1 else 0.0,
        f"{prefix}_p50_ms": statistics.median(s),
        f"{prefix}_p99_ms": s[max(1, math.ceil(99 * n / 100)) - 1],
        f"{prefix}_min_ms": s[0],
        f"{prefix}_max_ms": s[-1],
    }


def append_csv(path, row):
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with open(path, newline="") as f:
            header = next(csv.reader(f))
        if header != list(row):
            raise SystemExit(f"{path} has a different header; move it aside before running")
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def clock_record(plog, pos0, pos1, pos2):
    """Clocks of the idle and inference windows from the telemetry lines PowerWindow.append_to just wrote to
    power.log (bytes [pos0, pos1) and [pos1, pos2)). Never raises: a failure is recorded, the measurement stays."""
    try:
        with open(plog, "rb") as f:
            f.seek(pos0)
            blob = f.read(pos2 - pos0)
        cut = pos1 - pos0
        lines = lambda b: b.decode(errors="replace").splitlines()  # noqa: E731
        return {"source": "power.log lines of this run's windows", "loaded_pct": clk.LOADED_PCT,
                "idle": clk.summarize(lines(blob[:cut])), "inference": clk.summarize(lines(blob[cut:]))}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def fmt(v, nd=4):
    return "" if v is None else (round(v, nd) if isinstance(v, float) else v)


def load_frame(path):
    """The replayed camera frame: 1920 x 1080 RGB uint8, resized if needed."""
    img = load_rgb(path)
    if tuple(img.shape[:2]) != (CAM_H, CAM_W):
        import torch.nn.functional as F
        x = img.permute(2, 0, 1).unsqueeze(0).float()
        x = F.interpolate(x, size=(CAM_H, CAM_W), mode="bilinear", align_corners=False)
        img = x.round().clamp(0, 255).byte()[0].permute(1, 2, 0).contiguous()
    return img


def preflight(args):
    print("== Environment (inside lpcv)")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    env = environment()
    for k, v in env.items():
        print(f"  {k:18s} {v}")
    bad = env_mismatches(env)
    print("  environment matches the original runs" if not bad else
          "  MISMATCH (pass --ignore-env on standalone Jetson setups): " + "; ".join(bad))
    print("  sensors:", compact(sensors()) or "(none readable)")
    print("\n== Power helper")
    print(f"  /course-power.log exists: {os.path.exists('/course-power.log')}")
    cls, src = load_power_window(args.power_dir)
    print(f"  imported PowerWindow from {src}")
    caught = []
    with window(cls, caught) as w:
        time.sleep(3.0)
    print(f"  3 s test window: mean_mw={w.mean_mw:.1f} n_samples={w.n_samples} duration_s={w.duration_s:.2f}")
    print(f"  warnings: {caught or 'none'}")
    print("\n== Files")
    for p in sorted((ROOT / "engines").glob("*.engine")):
        print(f"  engine {p.name} {p.stat().st_size / 2**20:.1f} MiB")
    print(f"  frame {args.frame} exists: {Path(args.frame).exists()}")


def run(args):
    from trt_common import EngineRunner, sha256

    cfg = DRY if args.dry_run else FULL
    out = Path(args.out)
    (out / "latency_raw").mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    pw_cls, pw_src = (NullWindow, None) if args.no_power else load_power_window(args.power_dir)

    engine_path = Path(args.engine)
    model = engine_path.stem                      # e.g. yolo26m_vd50s0_576x1024_fp16
    build = {}
    bj = engine_path.with_suffix(".build.json")
    if bj.exists():
        build = json.loads(bj.read_text())
    else:
        print(f"  WARNING: no {bj.name}; precision is taken from the engine name")
    # precision: build record first, else the name suffix (_fp16 / _int8 / _fp32)
    precision = build.get("precision") or model.rsplit("_", 1)[-1]
    board = args.board or read_text(ROOT / ".board") or ""
    if not board:
        print("  WARNING: board hostname unknown (run host_check.sh outside lpcv, or pass --board)")
    attempt = 1
    if (out / "efficiency.csv").exists():
        with open(out / "efficiency.csv", newline="") as f:
            attempt += sum(r["session"] == args.session and r["model"] == model and r["run_type"] == args.run_type
                           for r in csv.DictReader(f))
    tag = f"{model}_{args.run_type}_{args.session}" + (f"_a{attempt}" if attempt > 1 else "")
    started, sens_start, t_run = now(), sensors(), time.perf_counter()
    print(f"[{started}] {model} run_type={args.run_type} session={args.session} attempt={attempt}"
          f"{' DRY RUN' if args.dry_run else ''}", flush=True)

    # 1. Engine, frame, buffers ----------------------------------------------
    env = environment()
    mismatches = env_mismatches(env)
    if mismatches and not (args.dry_run or args.ignore_env):
        raise SystemExit("environment differs (pass --ignore-env on standalone Jetson setups): " + "; ".join(mismatches))
    runner = EngineRunner(engine_path)
    in_dtype = runner.inp.dtype
    # An explicit-quantization (Q/DQ) INT8 engine still takes FP32 input; the letterbox writes any float dtype.
    if in_dtype not in (torch.float32, torch.float16):
        raise SystemExit(f"engine input dtype {in_dtype} is not float32/float16; the letterbox cannot fill it")
    frame = load_frame(args.frame).cuda()
    torch.cuda.synchronize()
    conf = args.conf

    idle_warn, busy_warn, lat = [], [], []

    # 2. Idle baseline, before any inference ---------------------------------
    time.sleep(cfg["settle_s"])
    print(f"  idle baseline {cfg['idle_s']:g} s (after {cfg['settle_s']:g} s settle)", flush=True)
    with window(pw_cls, idle_warn) as idle:
        time.sleep(cfg["idle_s"])

    with torch.inference_mode():
        # 3. Warm-up ---------------------------------------------------------
        n_warm, t_end = 0, time.perf_counter() + cfg["warmup_s"]
        while time.perf_counter() < t_end:
            runner.frame(frame, conf)
            torch.cuda.synchronize()
            n_warm += 1
        boxes = runner.frame(frame, conf)
        n_boxes = int(boxes[0].shape[0])

        # 4. Timed frames ----------------------------------------------------
        for _ in range(cfg["n_timed"]):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            runner.frame(frame, conf)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1e3)

        # 5. Sustained energy loop -------------------------------------------
        print(f"  energy loop {cfg['energy_s']:.0f} s", flush=True)
        n_energy = 0
        with window(pw_cls, busy_warn) as busy:
            t_end = time.perf_counter() + cfg["energy_s"]
            while time.perf_counter() < t_end:
                runner.frame(frame, conf)
                torch.cuda.synchronize()
                n_energy += 1

        # 6. Time split, outside the measured regions ----------------------------
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        split = {"resize": [], "network": [], "d2h": [], "cpu_post": [], "total": []}
        s = runner.stream
        from common import letterbox, decode
        for _ in range(cfg["n_split"]):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.stream(s):
                ev[0].record(s)
                _, (r, top, left) = letterbox(frame, out=runner.inp, H=runner.H, W=runner.W)
                ev[1].record(s)
                runner.ctx.execute_async_v3(s.cuda_stream)
                ev[2].record(s)
                runner.host_out.copy_(runner.out, non_blocking=True)
                ev[3].record(s)
            s.synchronize()
            t1 = time.perf_counter()
            decode(runner.host_out[0].float(), r, top, left, CAM_H, CAM_W, conf)
            t2 = time.perf_counter()
            split["resize"].append(ev[0].elapsed_time(ev[1]))
            split["network"].append(ev[1].elapsed_time(ev[2]))
            split["d2h"].append(ev[2].elapsed_time(ev[3]))
            split["cpu_post"].append((t2 - t1) * 1e3)
            split["total"].append((t2 - t0) * 1e3)

    # ---- Everything below is outside the measured regions -------------------
    finished, sens_end = now(), sensors()
    st = latency_stats(lat)
    sp = {f"split_{k}_p50_ms": statistics.median(v) for k, v in split.items()}
    engine_sha = sha256(engine_path)
    if build.get("engine_sha256") and build["engine_sha256"] != engine_sha:
        print("  WARNING: engine sha256 differs from its .build.json (engine rebuilt or replaced?)")
    raw = out / "latency_raw" / f"{tag}.csv"
    raw.write_text("latency_ms\n" + "\n".join(f"{v:.6f}" for v in lat) + "\n")

    label = f"{args.session} {model} {args.run_type}"
    plog = out / "power.log"
    size = lambda: plog.stat().st_size if plog.exists() else 0  # noqa: E731
    pos0 = size()
    idle.append_to(str(plog), f"{label} idle")
    pos1 = size()
    busy.append_to(str(plog), f"{label} inference")
    pos2 = size()
    clocks = clock_record(plog, pos0, pos1, pos2)
    T, N = busy.duration_s, n_energy
    net = busy.mean_mw - idle.mean_mw
    power = {"idle_mw": idle.mean_mw, "idle_samples": idle.n_samples, "idle_s": idle.duration_s,
             "busy_mw": busy.mean_mw, "busy_samples": busy.n_samples, "busy_T_s": T, "busy_N": N,
             "net_mw": net, "energy_mj": net * T / N, "gross_energy_mj": busy.mean_mw * T / N,
             "energy_loop_fps": N / T}
    for interval, w, warn, n in (("idle", idle, idle_warn, ""), ("inference", busy, busy_warn, N)):
        append_csv(out / "energy_windows.csv", {
            "session": args.session, "model": model, "run_type": args.run_type, "attempt": attempt,
            "interval": interval, "label": f"{label} {interval}", "mean_mw": fmt(w.mean_mw, 1),
            "n_samples": w.n_samples, "duration_s": fmt(w.duration_s, 4), "n_frames": n,
            "warnings": " | ".join(warn)})

    row = {
        "session": args.session, "run_type": args.run_type, "model": model,
        "precision": precision, "attempt": attempt, "dry_run": args.dry_run,
        "started_at": started, "finished_at": finished,
        "container_hostname": env["container_hostname"], "board": board,
        "power_mode": env["power_mode"], "torch": env["torch"], "tensorrt": env["tensorrt"],
        "engine": engine_path.name, "engine_sha256": engine_sha, "onnx": build.get("onnx", ""),
        "input_hw": f"{runner.H}x{runner.W}", "frame_hw": f"{CAM_H}x{CAM_W}", "conf": conf,
        "boxes_on_frame": n_boxes, "n_warmup": n_warm, "n_timed": len(lat),
        **{k: fmt(v) for k, v in st.items()},
        **{k: fmt(v) for k, v in sp.items()},
        "idle_mw": fmt(power["idle_mw"], 1), "idle_samples": power["idle_samples"],
        "busy_mw": fmt(power["busy_mw"], 1), "busy_samples": power["busy_samples"],
        "busy_T_s": fmt(power["busy_T_s"]), "busy_N": N, "energy_loop_fps": fmt(power["energy_loop_fps"], 2),
        "net_mw": fmt(power["net_mw"], 1), "energy_mj": fmt(power["energy_mj"]),
        "gross_energy_mj": fmt(power["gross_energy_mj"]),
        "layer_precision_counts": compact(build.get("layer_precision_counts", {})),
        "telemetry_warnings": " | ".join(idle_warn + busy_warn), "env_mismatches": " | ".join(mismatches),
        "sensors_start": compact(sens_start), "sensors_end": compact(sens_end),
        "raw_file": str(raw.relative_to(out)),
    }
    append_csv(out / "efficiency.csv", row)
    provenance = {"session": args.session, "run_type": args.run_type, "board": board,
                  "container_hostname": env["container_hostname"], "precision": precision,
                  "engine": engine_path.name, "engine_sha256": engine_sha,
                  "input_dtype": str(in_dtype).replace("torch.", ""), "dry_run": args.dry_run}
    record = {"provenance": provenance, "row": row, "env": env, "config": cfg, "latency_stats": st, "split": split,
              "power": power, "clocks": clocks, "io": runner.io_summary(), "build": build,
              "power_window_src": pw_src, "sensors_start": sens_start, "sensors_end": sens_end,
              "wall_s": time.perf_counter() - t_run}
    rec_path = out / "runs" / f"{tag}.json"
    rec_path.write_text(json.dumps(record, indent=2))
    (out / ".last_run").write_text(str(rec_path) + "\n")

    print(f"  P50 {st['lat_p50_ms']:.2f} ms  P99 {st['lat_p99_ms']:.2f} ms  mean {st['lat_mean_ms']:.2f} ms  "
          f"(33.3 ms budget: {'MET' if st['lat_p99_ms'] <= 33.3 else 'MISSED'} at P99)")
    print(f"  split P50: resize {sp['split_resize_p50_ms']:.2f}  network {sp['split_network_p50_ms']:.2f}  "
          f"d2h {sp['split_d2h_p50_ms']:.2f}  cpu {sp['split_cpu_post_p50_ms']:.2f}  total {sp['split_total_p50_ms']:.2f} ms")
    print(f"  idle {power['idle_mw']:.0f} mW ({power['idle_samples']} samples)  busy {power['busy_mw']:.0f} mW "
          f"({power['busy_samples']} samples)  N={N} T={T:.2f} s  E={power['energy_mj']:.2f} mJ/frame (net)")
    print(f"  clocks, inference window: {clk.describe(clocks.get('inference'))}")
    print(f"  clocks, idle window:      {clk.describe(clocks.get('idle'))}")
    if idle_warn or busy_warn:
        print("  TELEMETRY WARNING (rerun this engine and note it):", idle_warn + busy_warn)
        sys.exit(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--engine")
    ap.add_argument("--session", default=None)
    ap.add_argument("--run-type", default="final", choices=["final", "drift", "canary"],
                    help="canary: the clock/latency reference run at the start of a session (not a result row)")
    ap.add_argument("--board", default=os.environ.get("BOARD", ""),
                    help="board hostname (default: $BOARD, else the .board file written by host_check.sh)")
    ap.add_argument("--frame", default=str(ROOT / "data" / "frame_1920x1080.png"))
    ap.add_argument("--conf", type=float, default=0.25, help="deployment score threshold")
    ap.add_argument("--power-dir", default=POWER_DIR_DEFAULT)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-power", action="store_true")
    ap.add_argument("--ignore-env", action="store_true")
    args = ap.parse_args()
    if args.preflight:
        return preflight(args)
    if not args.engine:
        ap.error("--engine is required")
    args.session = args.session or ("dry" if args.dry_run else "S" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    args.out = args.out or str(ROOT / ("results_dryrun" if args.dry_run else "results") / "board")
    run(args)


if __name__ == "__main__":
    main()
