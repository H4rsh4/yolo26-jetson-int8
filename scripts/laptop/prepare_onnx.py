"""One command for when the Colab zips have been unzipped into the project root: make every
board ONNX file that is missing.

  uv run --no-sync python scripts/laptop/prepare_onnx.py                 # every runs/train/*_vd_e30_s*_<tag> (tag = GPU: a100, g4, ...)
  uv run --no-sync python scripts/laptop/prepare_onnx.py --dry-run       # only print what it would do
  uv run --no-sync python scripts/laptop/prepare_onnx.py --runs "l_vd_e30_s1_*"     # other run folders (glob)
  # 5-epoch runs live apart, in runs/train_e5/, and their ONNX files in models/onnx/e5/:
  uv run --no-sync python scripts/laptop/prepare_onnx.py --runs-dir runs/train_e5 --onnx-dir models/onnx/e5 --runs "*"

For each runs/train/<x>_vd_e<E>_s<seed>_<tag>/weights/last.pt:
  1. export   -> models/onnx/yolo26<x>_vd<E>s<seed>_576x1024.onnx      (export_onnx.py settings, if missing)
  2. check    ONNX Runtime vs PyTorch on data/frame_1920x1080.png     (check_onnx.py; result into the
              manifest entry, figure into models/onnx/checks/; a failed check stops that model)
  3. quantize l and m only -> <stem>_qdq.onnx, <stem>_qdq-s8.onnx, <stem>_qdq-cls.onnx (+ .json)   (quantize_onnx.py, if missing)
              n and s stay floating point (FP16 on the board)
  4. manifest models/onnx/manifest.json: entries for the FP32 file (by export_onnx.py) and for each Q/DQ file
  5. trt      parse each file with the laptop's TensorRT 10.11.0.33 (the board's version; `trt` group),
              record parse result and Q/DQ layer counts in the manifest (skipped if TensorRT is absent)
Tests: --runs-dir, --onnx-dir and --calib-n redirect everything away from runs/train and models/onnx.
Idempotent: every step is skipped when its output exists (and the manifest entry matches the weights' sha256);
prints one line per action. Calibration (512 images, ORT on the CPU) takes about 20 min (m) to 30 min (l) per model.
Needs the `quant` dependency group (uv sync --inexact --group quant).
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import ROOT  # noqa: E402

ONNX_DIR = ROOT / "models" / "onnx"
RUN_RE = re.compile(r"^(?P<x>[nsml])_vd_e(?P<ep>\d+)_s(?P<seed>\d+)_(?P<tag>[a-z][a-z0-9]*)$")  # tag = GPU: a100, g4
Q_VARIANTS = ("qdq", "qdq-s8", "qdq-cls")   # quantize_onnx.py: _qdq plus its derived variants
QUANTIZE_SIZES = ("l", "m")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest():
    p = ONNX_DIR / "manifest.json"  # ONNX_DIR may be redirected by --onnx-dir (tests)
    return json.loads(p.read_text()) if p.exists() else {}


def trt_parse(path):
    """Parse with the laptop's TensorRT (the board's version, 10.11.0.33, from the `trt` group) and
    count Q/DQ layers: catches a file the board's parser would reject, without building anything."""
    try:
        import tensorrt as trt
    except ImportError:
        return None
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    ok = parser.parse(Path(path).read_bytes())
    types = [network.get_layer(i).type for i in range(network.num_layers)] if ok else []
    return {"tensorrt": trt.__version__, "parsed": bool(ok),
            "errors": [str(parser.get_error(i)) for i in range(parser.num_errors)],
            "network_layers": len(types), "quantize_layers": sum(t == trt.LayerType.QUANTIZE for t in types),
            "dequantize_layers": sum(t == trt.LayerType.DEQUANTIZE for t in types)}


def main():
    global ONNX_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="*_vd_e30_s*_*", help="glob of run folders under runs/train")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-quantize", action="store_true", help="export and check only")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs" / "train"), help="tests only")
    ap.add_argument("--onnx-dir", default=str(ONNX_DIR), help="tests only (default models/onnx)")
    ap.add_argument("--calib-n", type=int, default=None, help="tests only: first n calibration images")
    ap.add_argument("--method", choices=["entropy", "max"], default="entropy",
                    help="calibration (entropy = the default; max for comparison)")
    args = ap.parse_args()
    ONNX_DIR = Path(args.onnx_dir)

    runs = sorted(p for p in Path(args.runs_dir).glob(args.runs) if p.is_dir() and RUN_RE.match(p.name))
    if not runs:
        print(f"no run folders matching runs/train/{args.runs} (x_vd_e<E>_s<seed>_<tag>)")
        return
    done, t_all = [], time.perf_counter()
    for run in runs:
        m = RUN_RE.match(run.name)
        x, ep, seed = m["x"], m["ep"], m["seed"]
        w = run / "weights" / "last.pt"
        name = f"yolo26{x}_vd{ep}s{seed}"
        fp = ONNX_DIR / f"{name}_576x1024.onnx"
        if not w.exists():
            print(f"[skip] {run.name}: no weights/last.pt yet")
            continue
        w_sha = sha256_file(w)
        entry = manifest().get(fp.name)

        # 1. export
        if fp.exists() and entry and entry.get("weights_sha256") not in (None, w_sha):
            print(f"[STOP] {fp.name} exists but was exported from other weights (sha256 {entry['weights_sha256'][:12]} "
                  f"vs {w_sha[:12]} now); delete it and its _qdq files to redo")
            continue
        if not fp.exists():
            print(f"[export] {w} -> {fp}")
            if not args.dry_run:
                from export_onnx import export
                export(w, name, ONNX_DIR)
                done.append(f"exported {fp.name}")
        else:
            print(f"[ok] {fp.name} exists")
        if args.dry_run:
            if x in QUANTIZE_SIZES and not args.no_quantize:
                for v in Q_VARIANTS:
                    q = ONNX_DIR / f"{fp.stem}_{v}.onnx"
                    print(f"[{'ok' if q.exists() else 'quantize'}] {q.name}")
            continue

        # 2. check against PyTorch
        entry = manifest().get(fp.name, {})
        if not (entry.get("check") or {}).get("ok"):
            from check_onnx import check
            print(f"[check] {fp.name} vs {w}")
            res = check(fp, w, fig=str(ONNX_DIR / "checks" / f"{fp.stem}.jpg"))
            from export_onnx import update_manifest
            entry = manifest().get(fp.name, {})
            entry["check"] = {k: v for k, v in res.items() if k not in ("onnx", "weights")}
            entry["check"]["checked_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            update_manifest(fp, entry)
            if not res["ok"]:
                print(f"[STOP] {fp.name}: ONNX and PyTorch disagree; not quantizing it")
                continue
            done.append(f"checked {fp.name}")
        else:
            print(f"[ok] {fp.name} checked against PyTorch")

        # 3. quantize (l and m)
        if x not in QUANTIZE_SIZES or args.no_quantize:
            continue
        from quantize_onnx import quantize
        written = quantize(fp, list(Q_VARIANTS), ROOT / "data" / "calib_train512.txt", args.calib_n, args.method, False)
        # 4. manifest entries for the Q/DQ files
        from export_onnx import update_manifest
        for v in Q_VARIANTS:
            q = ONNX_DIR / f"{fp.stem}_{v}.onnx"
            rj = q.with_suffix(".json")
            if not q.exists() or not rj.exists():
                continue
            if q in written or q.name not in manifest():
                r = json.loads(rj.read_text())
                update_manifest(q, {
                    "file": q.name, "source_onnx": fp.name, "source_sha256": r["source_sha256"],
                    "weights": entry.get("weights"), "weights_sha256": w_sha,
                    "sha256": r["output_sha256"], "bytes": q.stat().st_size, "opset": r["opset"],
                    "ir_version": r["ir_version"], "inputs": entry.get("inputs"), "outputs": entry.get("outputs"),
                    "quantization": {"variant": v, "tool": r["tool"], "tool_versions": r["tool_versions"],
                                     "weights": r["weights"], "activations": r["activations"],
                                     "calibration_method": r["calibration"]["method"],
                                     "calibration_list": r["calibration"]["list"],
                                     "calibration_list_sha256": r["calibration"]["list_sha256"],
                                     "n_qdq_pairs": r["n_quantize_linear"],
                                     "n_conv_quantized": r["n_conv_quantized"], "n_conv": r["n_conv"],
                                     "report": rj.name},
                    "note": "params/MACs as for the source ONNX (same graph, Q/DQ added); see results/model_cost.csv",
                })
                done.append(f"quantized {q.name}" if q in written else f"manifest entry {q.name}")

        # 5. parse every file of this model with the board's TensorRT version, if the `trt` group is installed
        for f in [fp] + [ONNX_DIR / f"{fp.stem}_{v}.onnx" for v in Q_VARIANTS]:
            e = manifest().get(f.name)
            if not f.exists() or e is None or (e.get("trt_parse") or {}).get("parsed"):
                continue
            res = trt_parse(f)
            if res is None:
                print("[note] TensorRT not installed (uv sync --inexact --group trt): parse check skipped")
                break
            e["trt_parse"] = res
            update_manifest(f, e)
            print(f"[trt] {f.name}: parsed {res['parsed']} with TensorRT {res['tensorrt']}, "
                  f"{res['network_layers']} layers, Q/DQ {res['quantize_layers']}/{res['dequantize_layers']}"
                  + ("" if res["parsed"] else f"  ERRORS {res['errors']}"))
            done.append(f"TensorRT parse {'ok' if res['parsed'] else 'FAILED'}: {f.name}")
    print(f"\nprepare_onnx: {len(done)} action(s) in {time.perf_counter() - t_all:.0f} s")
    for d in done:
        print(f"  {d}")


if __name__ == "__main__":
    main()
