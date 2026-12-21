"""Build a TensorRT engine from an ONNX file with the TensorRT Python API.
Run on the Jetson inside lpcv, while you hold the board (a build loads the GPU).

  python3 scripts/board/build_engine.py --onnx models/onnx/yolo26m_vd50s0_576x1024.onnx            # fp16 (auto)
  python3 scripts/board/build_engine.py --onnx models/onnx/yolo26m_vd50s0_576x1024_qdq.onnx        # int8 (auto: Q/DQ found)
  python3 scripts/board/build_engine.py --onnx ... --precision fp16 --timing-cache engines/timing.cache

Precisions:
  fp16           FP16 builder flag (the original engines; unchanged).
  int8           explicit quantization: the ONNX carries Q/DQ nodes (scripts/laptop/quantize_onnx.py);
                 FP16 + INT8 builder flags, NO calibrator: TensorRT takes every scale from the Q/DQ
                 nodes and runs the layers between them in INT8, the rest in FP16.
  auto (default) int8 if the parsed network has Q/DQ layers, else fp16.
  fp32           no reduced-precision flag (reference only).
  int8-implicit  FALLBACK ONLY (the original plan): implicit quantization of a
                 floating-point ONNX with TensorRT's entropy calibrator (deprecated in TensorRT 10).
                 Needs --calib-list or --calib-dir; writes <engine>.calib.cache.

Writes engines/<onnx stem>_<precision>.engine plus, next to it (and copies in results/board/engines/):
  .layers.json  engine inspector output (per-layer formats, tactic)
  .build.json   build time, TensorRT version, quantization mode, layer counts by precision,
                share of INT8 layers, timing cache use, hashes

Each engine file is kept and reused: a rebuild may choose different kernels.

Timing cache (--timing-cache PATH): read if present, written back after the build. Entries are
keyed by layer configuration (types, formats, shapes), not by weights or builder flags, so one cache
serves FP16 and INT8 builds and the seed-1 builds reuse the seed-0 timings. A cache from another
TensorRT version or GPU is rejected by TensorRT; the build then starts from an empty cache.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import tensorrt as trt
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from trt_common import LOGGER, sha256  # noqa: E402
from common import ROOT, letterbox, load_rgb  # noqa: E402


class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    """int8-implicit fallback only: post-training calibration on letterboxed images (same
    preprocessing as inference). Implicit quantization is deprecated in TensorRT 10; the
    primary INT8 path is explicit Q/DQ made on the laptop."""

    def __init__(self, files, H, W, cache_path):
        super().__init__()
        self.files, self.i, self.cache_path = files, 0, Path(cache_path)
        self.buf = torch.empty((1, 3, H, W), dtype=torch.float32, device="cuda")
        self.H, self.W = H, W

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self.i >= len(self.files):
            return None
        letterbox(load_rgb(self.files[self.i]).cuda(), out=self.buf, H=self.H, W=self.W)
        torch.cuda.synchronize()
        self.i += 1
        if self.i % 64 == 0:
            print(f"  calibration batch {self.i}/{len(self.files)}", flush=True)
        return [int(self.buf.data_ptr())]

    def read_calibration_cache(self):
        return self.cache_path.read_bytes() if self.cache_path.exists() else None

    def write_calibration_cache(self, cache):
        self.cache_path.write_bytes(bytes(cache))


def dtype_of(fmt):
    fmt = str(fmt).lower()
    if "int8" in fmt:
        return "int8"
    if re.search(r"fp16|half", fmt):
        return "fp16"
    if re.search(r"fp32|float", fmt):
        return "fp32"
    if re.search(r"int32|int64|bool", fmt):
        return "int/bool"
    return "other"


def layer_dtypes(layer, key):
    return [dtype_of(t.get("Format/Datatype", "")) for t in (layer.get(key) or []) if isinstance(t, dict)]


def precision_counts(info):
    """Count engine layers by the precision they run in: int8 if any input or output tensor of
    the layer is INT8 (an INT8 kernel, or a fused quantize/dequantize at its boundary), else fp16 if
    any is FP16, else fp32, else int/bool (indices, TopK/Gather bookkeeping). For FP16 engines
    this equals the original rule (first output's datatype) except for layers whose first output
    is int/bool while an input is FP16."""
    counts = {}
    for layer in info.get("Layers", []):
        if not isinstance(layer, dict):
            counts["unknown"] = counts.get("unknown", 0) + 1
            continue
        d = set(layer_dtypes(layer, "Inputs") + layer_dtypes(layer, "Outputs"))
        k = next((p for p in ("int8", "fp16", "fp32", "int/bool") if p in d), "other")
        counts[k] = counts.get(k, 0) + 1
    return counts


def output_precision_counts(info):
    """The original rule: count engine layers by the datatype of their first output."""
    counts = {}
    for layer in info.get("Layers", []):
        if not isinstance(layer, dict):
            counts["unknown"] = counts.get("unknown", 0) + 1
            continue
        outs = layer_dtypes(layer, "Outputs") or ["other"]
        counts[outs[0]] = counts.get(outs[0], 0) + 1
    return counts


def layer_table(info):
    """Compact per-layer list: name, type, input/output precisions (for reading the INT8 coverage)."""
    rows = []
    for layer in info.get("Layers", []):
        if isinstance(layer, dict):
            rows.append({"name": layer.get("Name"), "type": layer.get("LayerType"),
                         "in": layer_dtypes(layer, "Inputs"), "out": layer_dtypes(layer, "Outputs")})
    return rows


def coverage(info):
    """INT8 coverage of the layers that do arithmetic: convolutions (Cask*Convolution*) and
    all layers except reformats/no-ops (data movement inserted by TensorRT)."""
    conv = {"int8": 0, "total": 0}
    compute = {}
    for layer in info.get("Layers", []):
        if not isinstance(layer, dict):
            continue
        t = str(layer.get("LayerType", ""))
        d = set(layer_dtypes(layer, "Inputs") + layer_dtypes(layer, "Outputs"))
        p = next((x for x in ("int8", "fp16", "fp32", "int/bool") if x in d), "other")
        if "Convolution" in t or t == "CaskJitConv":
            conv["total"] += 1
            conv["int8"] += p == "int8"
        if t not in ("Reformat", "NoOp"):
            compute[p] = compute.get(p, 0) + 1
    n = sum(compute.values())
    return {"conv_layers": conv, "compute_layer_precision_counts": compute,
            "int8_share_compute_layers": round(compute.get("int8", 0) / n, 4) if n else None}


def count_qdq_layers(network):
    q = dq = 0
    for i in range(network.num_layers):
        t = network.get_layer(i).type
        q += t == trt.LayerType.QUANTIZE
        dq += t == trt.LayerType.DEQUANTIZE
    return q, dq


def calib_files(args):
    if args.calib_list:
        lines = Path(args.calib_list).read_text().splitlines()
        files = [ROOT / s.strip() for s in lines if s.strip()]
    else:
        files = sorted(p for p in Path(args.calib_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return files[: args.calib_n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--precision", choices=["auto", "fp16", "int8", "fp32", "int8-implicit"], default="auto")
    ap.add_argument("--out", default=None, help="engine path (default engines/<stem>_<precision>.engine)")
    ap.add_argument("--workspace-mib", type=int, default=2048)
    ap.add_argument("--timing-cache", default=None, help="timing cache file: read if present, written after the build")
    ap.add_argument("--calib-list", default=None, help="int8-implicit only: list of images (e.g. data/calib_train512.txt)")
    ap.add_argument("--calib-dir", default=None, help="int8-implicit only: folder of images")
    ap.add_argument("--calib-n", type=int, default=512)
    ap.add_argument("--force", action="store_true", help="rebuild even if the engine exists")
    ap.add_argument("--records-dir", default=str(ROOT / "results" / "board" / "engines"),
                    help="where copies of .build.json/.layers.json go (laptop trials: anywhere but results/board)")
    args = ap.parse_args()

    onnx_path = Path(args.onnx).resolve()
    precision = args.precision
    if precision == "auto":                       # decide from the file name first: no parse needed to skip
        precision = "int8" if "_qdq" in onnx_path.stem else "fp16"
    out = Path(args.out) if args.out else ROOT / "engines" / f"{onnx_path.stem}_{precision}.engine"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.force:
        print(f"{out} exists; reusing it (pass --force to rebuild)")
        return

    builder = trt.Builder(LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse(onnx_path.read_bytes()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX parse failed")
    inp = network.get_input(0)
    _, _, H, W = tuple(inp.shape)
    n_q, n_dq = count_qdq_layers(network)
    print(f"parsed {onnx_path.name}: input {inp.name} {tuple(inp.shape)}, "
          f"output {network.get_output(0).name} {tuple(network.get_output(0).shape)}, "
          f"{network.num_layers} network layers, Q/DQ layers {n_q}/{n_dq}")
    if args.precision == "auto" and (n_q + n_dq > 0) != (precision == "int8"):
        raise SystemExit(f"file name says {precision} but the network has {n_q + n_dq} Q/DQ layers; "
                         f"pass --precision explicitly")
    if precision == "int8" and n_q + n_dq == 0:
        raise SystemExit("--precision int8 is explicit quantization and needs a Q/DQ ONNX "
                         "(scripts/laptop/quantize_onnx.py); for calibration on the board use int8-implicit")
    if precision in ("fp16", "fp32", "int8-implicit") and n_q + n_dq > 0:
        raise SystemExit(f"{onnx_path.name} has Q/DQ nodes: build it with --precision int8")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mib << 20)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    flags, calib = [], None
    if precision in ("fp16", "int8", "int8-implicit"):
        config.set_flag(trt.BuilderFlag.FP16)
        flags.append("FP16")
    if precision in ("int8", "int8-implicit"):
        config.set_flag(trt.BuilderFlag.INT8)
        flags.append("INT8")
    if precision == "int8-implicit":
        if not (args.calib_list or args.calib_dir):
            raise SystemExit("--precision int8-implicit needs --calib-list or --calib-dir")
        files = calib_files(args)
        print(f"FALLBACK: implicit INT8, TensorRT entropy calibration on {len(files)} images")
        calib = EntropyCalibrator(files, H, W, out.with_suffix(".calib.cache"))
        config.int8_calibrator = calib
    elif precision == "int8":
        print("explicit quantization: scales from the Q/DQ nodes, no calibrator")

    tc_rec = None
    if args.timing_cache:
        tc_path = Path(args.timing_cache)
        blob = tc_path.read_bytes() if tc_path.exists() else b""
        cache = config.create_timing_cache(blob)
        loaded = bool(blob) and config.set_timing_cache(cache, ignore_mismatch=False)
        if blob and not loaded:
            print(f"timing cache {tc_path} rejected (other TensorRT version or GPU?); starting empty")
            cache = config.create_timing_cache(b"")
            config.set_timing_cache(cache, ignore_mismatch=False)
        elif not blob:
            config.set_timing_cache(cache, ignore_mismatch=False)
        tc_rec = {"path": str(tc_path), "loaded_existing": loaded, "bytes_before": len(blob)}
        print(f"timing cache {tc_path}: {'loaded ' + str(len(blob)) + ' bytes' if loaded else 'new'}")

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    build_s = time.perf_counter() - t0
    if serialized is None:
        raise SystemExit("engine build failed")
    out.write_bytes(bytes(serialized))
    print(f"built {out} in {build_s:.0f} s ({out.stat().st_size / 2**20:.1f} MiB)")
    if tc_rec is not None:
        data = bytes(config.get_timing_cache().serialize())
        tmp = Path(str(tc_rec["path"]) + ".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        os.replace(tmp, tc_rec["path"])
        tc_rec["bytes_after"] = len(data)

    engine = trt.Runtime(LOGGER).deserialize_cuda_engine(bytes(serialized))
    inspector = engine.create_engine_inspector()
    info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    out.with_suffix(".layers.json").write_text(json.dumps(info, indent=1))
    counts = precision_counts(info)
    n_layers = sum(counts.values())
    record = {
        "engine": out.name, "onnx": onnx_path.name, "onnx_sha256": sha256(onnx_path),
        "engine_sha256": sha256(out), "precision": precision,
        "quantization": {"int8": "explicit", "int8-implicit": "implicit"}.get(precision, "none"),
        "builder_flags": flags, "network_qdq_layers": {"quantize": n_q, "dequantize": n_dq},
        "tensorrt": trt.__version__, "torch": torch.__version__, "build_s": round(build_s, 1),
        "workspace_mib": args.workspace_mib, "input_hw": [H, W],
        "calib_images": len(calib.files) if calib else 0,
        "timing_cache": tc_rec,
        "n_layers": n_layers, "layer_precision_counts": counts,
        "int8_share": round(counts.get("int8", 0) / n_layers, 4) if n_layers else None,
        "layer_precision_rule": "int8 if any input/output tensor of the engine layer is INT8, else fp16 if "
                                "any is FP16, else fp32, else int/bool (engine inspector formats)",
        "layer_output_precision_counts": output_precision_counts(info),
        **coverage(info),
        "layers": layer_table(info),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out.with_suffix(".build.json").write_text(json.dumps(record, indent=2))
    # copies under results/ so that copying results/board back brings the build records along
    rec_dir = Path(args.records_dir)
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / f"{out.stem}.build.json").write_text(json.dumps(record, indent=2))
    (rec_dir / f"{out.stem}.layers.json").write_text(json.dumps(info, indent=1))
    print(f"layers by precision: {counts}  (INT8 share {record['int8_share']})")


if __name__ == "__main__":
    main()
