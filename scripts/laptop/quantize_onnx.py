"""FP32 ONNX in, explicit-quantization (Q/DQ) INT8 ONNX out, for TensorRT on the board.

  uv run --no-sync python scripts/laptop/quantize_onnx.py --onnx models/onnx/yolo26l_vd50s0_576x1024.onnx
  uv run --no-sync python scripts/laptop/quantize_onnx.py --onnx ... --variants qdq        # skip the -s8 variant
  uv run --no-sync python scripts/laptop/quantize_onnx.py --make-calib-list                # rewrite data/calib_train512.txt

Writes, next to the source <stem>.onnx:
  <stem>_qdq.onnx     every eligible layer quantized
  <stem>_qdq-s8.onnx  same calibration, with the stride-8 branch of the Detect head left in
                      floating point (the first fallback for small objects)
  <stem>_qdq-cls.onnx same calibration, with the class branch of the Detect head (one2one_cv3.*, all three
                      strides) left in floating point: the fallback chosen with the INT8 sensitivity sweep
                      (scripts/laptop/int8_sweep.py), where it alone recovered most of the INT8 loss
  <stem>_qdq-cs8.onnx the -cls and -s8 selections together (M1-CS8)
  <stem>_qdq-head.onnx the whole Detect head in floating point (M1-H)
  <stem>_qdq-c19.onnx the class branch and neck module 19 in floating point (M1-C19)
  <stem>_qdq.json / <stem>_qdq-<variant>.json   what was quantized, how, and on what data
  <stem>_qdq.calib.json                  per-tensor activation ranges (amax), for reuse

Tool: NVIDIA Model Optimizer (nvidia-modelopt, modelopt.onnx.quantization), INT8 mode,
its TensorRT-oriented Q/DQ placement, calibration run by ONNX Runtime on the laptop:
  - weights: per-channel (output-channel axis), symmetric, INT8, zero point 0
  - activations: per-tensor, symmetric, INT8, zero point 0 (TensorRT needs zero points of 0)
  - calibration: entropy (KL divergence) on data/calib_train512.txt (512 VisDrone train
    images, letterboxed by scripts/common.py exactly as at inference), histograms with
    TensorRT EntropyCalibrator2's resolution (2048 bins per sign, 127 levels per sign;
    ORT/ModelOpt's default of 128 bins would reduce the KL search to almost max calibration)
  - excluded: the end-to-end post-processing of the Detect module (everything under
    /model.<det>/ that is not a one2one_cv convolution branch: box decode, Sigmoid, TopK,
    GatherElements, ...), so TopK/Gather see floating-point scores and boxes
  - the graph outside Q/DQ stays FP32 (high_precision_dtype fp32); the board's builder
    sets FP16 + INT8, so non-quantized layers run in FP16 exactly as in the FP16 engine.
The -s8 and -cls variants are derived from the _qdq graph by removing the Q/DQ pairs that feed
the stride-8 Detect branch (one2one_cv2.0 box and one2one_cv3.0 class convs), or the class branch at
every stride (one2one_cv3.*); every other scale is identical, so each differs from _qdq only there.

Calibration speed (m, 512 images, laptop CPU): ~22 min for entropy (ORT forward ~0.45 s/image plus
ORT/ModelOpt's numpy histograms ~2 s/image), ~4 min for --method max (max |x|, for comparison).
--hist-device cuda builds the histograms with torch on the GPU (same bins and merge rule; identical
scales on an 8-image test) but was slower on the RTX 4060 (atomic contention in bincount): not used.

Needs the `quant` dependency group (uv sync --inexact --group quant).
"""
import argparse
import collections
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, letterbox, load_rgb  # noqa: E402

CALIB_LIST = ROOT / "data" / "calib_train512.txt"
CALIB_SEED, CALIB_N = 0, 512
TRAIN_DIR = ROOT / "datasets" / "VisDrone" / "images" / "train"
# Histogram resolution of TensorRT's IInt8EntropyCalibrator2 (2048 bins over |x|, 128 levels),
# expressed for ORT's signed histogram over [-t, t].
ENTROPY_BINS, ENTROPY_QBINS = 4096, 255


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    p = Path(p).resolve()
    return (p.relative_to(ROOT).as_posix()) if ROOT in p.parents else str(p)


# ---------------------------------------------------------------- calibration data
def make_calib_list(path=CALIB_LIST, seed=CALIB_SEED, n=CALIB_N):
    """Seeded, reproducible choice of n train images (sorted listing, random.Random(seed).sample)."""
    files = sorted(p.name for p in TRAIN_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    pick = sorted(random.Random(seed).sample(files, n))
    Path(path).write_text("".join(f"{rel(TRAIN_DIR / f)}\n" for f in pick), newline="\n")
    print(f"wrote {rel(path)}: {n} of {len(files)} train images, seed {seed}, sha256 {sha256_file(path)}")


def read_calib_list(path, n=None):
    files = [ROOT / line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    return files[:n] if n else files


def make_reader(files, input_name):
    """ORT CalibrationDataReader that letterboxes one image at a time (no 3.6 GB array in RAM)."""
    from onnxruntime.quantization import CalibrationDataReader

    class LetterboxReader(CalibrationDataReader):
        def __init__(self):
            self.i, self.t0 = 0, time.perf_counter()

        @staticmethod
        def load(f):
            return {input_name: letterbox(load_rgb(f))[0].numpy()}

        def get_first(self):
            return self.load(files[0])

        def get_next(self):
            if self.i >= len(files):
                return None
            x = self.load(files[self.i])
            self.i += 1
            if self.i % 32 == 0 or self.i == len(files):
                dt = time.perf_counter() - self.t0
                print(f"  calibration image {self.i}/{len(files)}  ({dt:.0f} s)", flush=True)
            return x

        def rewind(self):
            self.i, self.t0 = 0, time.perf_counter()

    return LetterboxReader()


def patch_entropy_bins(num_bins, num_quantized_bins):
    """ModelOpt passes no bin counts to ORT's EntropyCalibrater (default 128/128, which leaves
    the KL search almost nothing to search). Wrap ModelOpt's calibrator factory to set them."""
    from onnxruntime.quantization import CalibrationMethod
    from modelopt.onnx.quantization import ort_patches
    orig = getattr(ort_patches, "_orig_create_calibrator", ort_patches._create_calibrator_with_extra_options)
    ort_patches._orig_create_calibrator = orig

    def create(model, op_types_to_calibrate=None, augmented_model_path="augmented_model.onnx",
               calibrate_method=CalibrationMethod.MinMax, use_external_data_format=False, extra_options={}):
        if calibrate_method == CalibrationMethod.Entropy:
            extra_options = {**extra_options, "num_bins": num_bins, "num_quantized_bins": num_quantized_bins}
        return orig(model, op_types_to_calibrate, augmented_model_path, calibrate_method,
                    use_external_data_format, extra_options)

    ort_patches._create_calibrator_with_extra_options = create
    # Same KL search as ORT's HistogramCollector.get_entropy_threshold, with the per-bin
    # Python loops replaced by array reductions (ORT's loops take ~3 s per tensor at 4096 bins).
    from onnxruntime.quantization.calibrate import HistogramCollector
    HistogramCollector.get_entropy_threshold = staticmethod(entropy_threshold)


def patch_gpu_histograms():
    """Build the per-image histograms on the GPU (torch) instead of numpy: same bins, same merge
    rule as ORT's HistogramCollector (ModelOpt's per-batch variant), integer counts. Calibration time
    is dominated by these histograms (~150 M values per image); the ORT forward pass stays on the CPU.
    Differences from numpy are limited to values lying exactly on a bin edge (float rounding)."""
    import torch
    from modelopt.onnx.quantization import ort_patches

    def edges_for(nb, t, f32=False):
        """np.histogram's bin edges for range (-t, t) (numpy widens an empty range to +-0.5)."""
        lo, hi = (-0.5, 0.5) if t == 0 else ((np.float32(-t), np.float32(t)) if f32 else (-float(t), float(t)))
        return np.linspace(lo, hi, nb + 1, endpoint=True, dtype=np.float32)

    def hist(x, edges):
        """np.histogram(x, bins=len(edges)-1, range=(edges[0], edges[-1])) counts, numpy's rule exactly:
        index from the bin width, then corrected against the float32 edges; last bin closed."""
        nb = len(edges) - 1
        e = torch.from_numpy(edges.astype(np.float64)).to(x.device)
        x = x[(x >= e[0]) & (x <= e[-1])]
        idx = torch.floor((x - e[0]) * (nb / (e[-1] - e[0]))).long().clamp_(0, nb - 1)
        idx -= (x < e[idx]).long()
        idx += ((x >= e[idx + 1]) & (idx != nb - 1)).long()
        return torch.bincount(idx, minlength=nb).cpu().numpy().astype(np.int64)

    def collect_value(collector, name_to_arr):
        hd = collector.histogram_dict
        for tensor, data_arr in name_to_arr.items():
            arrs = data_arr if isinstance(data_arr, list) else [data_arr]
            x = torch.cat([torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).reshape(-1) for a in arrs])
            x = x.to("cuda").double()
            if x.numel():
                mn, mx = np.float32(x.min().item()), np.float32(x.max().item())
            else:
                mn = mx = np.float32(0)
            mn = np.finfo(np.float32).tiny if np.isinf(mn) or np.isnan(mn) else mn
            mx = np.finfo(np.float32).max if np.isinf(mx) or np.isnan(mx) else mx
            thr = max(abs(mn), abs(mx))
            if tensor not in hd:
                edges = edges_for(collector.num_bins, thr)
                hd[tensor] = (hist(x, edges), edges, mn, mx, thr)
                continue
            old_hist, old_edges, old_min, old_max, old_thr = hd[tensor]
            if thr <= old_thr:
                h = hist(x, edges_for(len(old_hist), old_thr, f32=True)) + old_hist
                hd[tensor] = (h, old_edges, min(old_min, mn), max(old_max, mx), old_thr)
            elif old_thr == 0:
                edges = edges_for(len(old_hist), thr, f32=True)
                hd[tensor] = (hist(x, edges) + old_hist, edges, min(old_min, mn), max(old_max, mx), thr)
            else:
                nb_old = len(old_hist)
                stride = 2 * old_thr / nb_old
                half_inc = int((thr - old_thr) // stride + 1)
                nb_new = nb_old + 2 * half_inc
                t = half_inc * stride + old_thr
                edges = edges_for(nb_new, t, f32=True)
                h = hist(x, edges)
                h[half_inc: nb_new - half_inc] += old_hist
                hd[tensor] = (h, edges, min(old_min, mn), max(old_max, mx), t)

    ort_patches._collect_value = collect_value


def entropy_threshold(histogram, num_quantized_bins):
    """Numerically the same as onnxruntime.quantization.calibrate.HistogramCollector.
    get_entropy_threshold (checked against it by --selftest): for each candidate window
    [-t, t] around the zero bin, reference p = window with outliers folded into the edge bins,
    candidate q = window merged into num_quantized_bins bins and expanded back (ORT's
    integer division included), both smoothed; pick the window with the smallest KL(p || q)."""
    from onnxruntime.quantization.calibrate import entropy
    from onnxruntime.quantization.quant_utils import smooth_distribution
    hist, hist_edges = histogram[0], histogram[1]
    num_bins = hist.size
    zero = num_bins // 2
    half_q = num_quantized_bins // 2
    dtype = hist_edges.dtype
    csum = np.concatenate([[0], np.cumsum(hist)])
    kl = np.zeros(zero - half_q + 1)
    thresholds = []
    for i in range(half_q, zero + 1):
        s, e = zero - i, min(zero + i + 1, num_bins)
        thresholds.append((hist_edges[s], hist_edges[e]))
        sliced = hist[s:e]
        p = sliced.copy()
        p[0] += csum[s]
        p[-1] += csum[-1] - csum[e]
        nonzeros = (p != 0).astype(np.int64)
        nm = sliced.size // num_quantized_bins
        qb = sliced[: num_quantized_bins * nm].reshape(num_quantized_bins, nm).sum(1).astype(np.int64)
        qb[-1] += sliced[num_quantized_bins * nm:].sum()
        norm = nonzeros[: num_quantized_bins * nm].reshape(num_quantized_bins, nm).sum(1)
        q = np.zeros(p.size, dtype=np.int64)
        with np.errstate(divide="ignore", invalid="ignore"):
            vals = np.where(norm != 0, qb / np.where(norm != 0, norm, 1), 0.0)
        q[: num_quantized_bins * nm] = np.repeat(vals, nm).astype(np.int64)
        p, q = smooth_distribution(p), smooth_distribution(q)
        kl[i - half_q] = np.inf if p is None or q is None else np.array(entropy(p, q), dtype=dtype)
    t = thresholds[int(np.argmin(kl))]
    if t[0] < histogram[2]:
        t = (histogram[2], t[1])
    if t[1] > histogram[3]:
        t = (t[0], histogram[3])
    return t


def selftest_entropy(n=6, seed=0):
    """Compare entropy_threshold with ORT's own implementation on random activation-like histograms."""
    from onnxruntime.quantization.calibrate import HistogramCollector
    rng = np.random.default_rng(seed)
    ref = HistogramCollector.__dict__["get_entropy_threshold"]
    if isinstance(ref, staticmethod):
        raise SystemExit("ORT's get_entropy_threshold is already patched in this process")
    for k in range(n):
        x = np.concatenate([rng.standard_normal(200000) * rng.uniform(0.2, 3),
                            rng.exponential(rng.uniform(0.5, 5), 3000) * rng.choice([-1, 1], 3000)]).astype(np.float32)
        x = np.maximum(x, -0.28) if k % 2 else x          # SiLU-like lower clip on half the cases
        t = float(np.abs(x).max())
        nb = [512, 1024, 4096][k % 3]
        hist, edges = np.histogram(x, nb, range=(-t, t))
        h = (hist, edges, np.float32(x.min()), np.float32(x.max()), t)
        t0 = time.perf_counter()
        a = ref(None, h, 255)
        t1 = time.perf_counter()
        b = entropy_threshold(h, 255)
        t2 = time.perf_counter()
        print(f"  ORT {t1 - t0:.2f} s, vectorized {t2 - t1:.2f} s")
        print(f"  bins {nb}: ORT {float(a[0]):.6f} {float(a[1]):.6f}  ours {float(b[0]):.6f} {float(b[1]):.6f}  "
              f"{'OK' if (a[0] == b[0] and a[1] == b[1]) else 'DIFF'}")


# ---------------------------------------------------------------- graph inspection
def detect_index(model):
    """Index of the Detect module in the exported node names (/model.<i>/one2one_cv2.0/...)."""
    for n in model.graph.node:
        m = re.match(r"^/model\.(\d+)/one2one_cv[23]\.", n.name)
        if m:
            return int(m.group(1))
    raise SystemExit("no /model.<i>/one2one_cv* nodes: not a YOLO26 end-to-end export?")


def postprocess_nodes(model, det):
    """Detect-module nodes outside the convolution branches: decode, sigmoid, TopK, gathers."""
    return [n.name for n in model.graph.node
            if n.name.startswith(f"/model.{det}/") and not n.name.startswith(f"/model.{det}/one2one_cv")]


def stride8_nodes(model, det):
    """The stride-8 (P3) branch of the one-to-one Detect head: box (cv2.0) and class (cv3.0) convs."""
    return [n.name for n in model.graph.node
            if re.match(rf"^/model\.{det}/one2one_cv[23]\.0/", n.name)]


def class_branch_nodes(model, det):
    """The class branch of the one-to-one Detect head at every stride: one2one_cv3.0, .1 and .2 convs."""
    return [n.name for n in model.graph.node
            if re.match(rf"^/model\.{det}/one2one_cv3\.", n.name)]


def class_stride8_nodes(model, det):
    """The union of the -cls and -s8 selections: the class branch at every stride plus the stride-8 box branch."""
    return sorted(set(class_branch_nodes(model, det)) | set(stride8_nodes(model, det)))


def head_nodes(model, det):
    """Every compute node of the Detect module /model.<det>/ (the sweep's fp-m<det> row): both branches at every
    stride; the post-processing nodes are included but carry no Q/DQ (they are excluded at calibration)."""
    return [n.name for n in model.graph.node
            if n.name.startswith(f"/model.{det}/") and n.op_type not in ("QuantizeLinear", "DequantizeLinear")]


C19_MODULE = 19  # yolo26l: the neck block that the 30-epoch sweep found second only to the head


def class_m19_nodes(model, det):
    """The class branch at every stride plus every compute node of module /model.19/ (the sweep's fp-cls19 group)."""
    m19 = [n.name for n in model.graph.node
           if n.name.startswith(f"/model.{C19_MODULE}/") and n.op_type not in ("QuantizeLinear", "DequantizeLinear")]
    return sorted(set(class_branch_nodes(model, det)) | set(m19))


DERIVED = {  # variant -> (node selector, reason)
    "qdq-s8": (stride8_nodes,
               "Stride-8 fallback: the stride-8 (P3) branch of the Detect head carries the smallest objects; its "
               "Conv inputs and weights are left unquantized (FP16 on the board), all other scales identical to the "
               "_qdq file"),
    "qdq-cls": (class_branch_nodes,
                "Class-branch fallback: the class branch of the Detect head (one2one_cv3.*, all strides) has "
                "heavy-tailed activations that one per-tensor INT8 scale either clips (entropy) or resolves too "
                "coarsely (max); in the INT8 sensitivity sweep on a test-dev subset it alone recovered most of the "
                "loss. Its Conv inputs and weights are left unquantized (FP16 on the board), all other scales "
                "identical to the _qdq file"),
    "qdq-cs8": (class_stride8_nodes,
                "M1-CS8: the class branch at every stride and the stride-8 box branch of the Detect "
                "head left unquantized (the union of -cls and -s8; at 30 epochs both mattered on the board), all "
                "other scales identical to the _qdq file"),
    "qdq-head": (head_nodes,
                 "M1-H: the whole Detect head (every one2one_cv2/cv3 convolution) left unquantized, "
                 "the sweep's whole-head row, all other scales identical to the _qdq file"),
    "qdq-c19": (class_m19_nodes,
                "M1-C19: the class branch at every stride and neck module 19 left unquantized; in "
                "the 30-epoch sweep on the test-dev subset module 19 was the only module outside the head that "
                "recovered a material share of the INT8 loss; all other scales identical to the _qdq file"),
}


def qdq_summary(model):
    """What the Q/DQ graph actually contains, read back from the graph (not from the tool's options)."""
    from onnx import numpy_helper
    g = model.graph
    init = {t.name: t for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    cons = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            cons[i].append(n)
    q = [n for n in g.node if n.op_type == "QuantizeLinear"]
    dq = [n for n in g.node if n.op_type == "DequantizeLinear"]

    def is_weight(n):
        p = prod.get(n.input[0])
        return n.input[0] in init or (p is not None and p.op_type == "QuantizeLinear" and p.input[0] in init)

    def arr(name):
        return numpy_helper.to_array(init[name]) if name in init else None

    w_dq = [n for n in dq if is_weight(n)]
    a_dq = [n for n in dq if not is_weight(n)]
    zps = [arr(n.input[2]) for n in dq if len(n.input) > 2 and n.input[2]]
    dtypes = collections.Counter(str(z.dtype) for z in zps if z is not None)
    w_scale_sizes = collections.Counter("per-channel" if arr(n.input[1]).size > 1 else "per-tensor" for n in w_dq)
    a_scale_sizes = collections.Counter("per-channel" if arr(n.input[1]).size > 1 else "per-tensor" for n in a_dq)
    w_axes = collections.Counter(next((a.i for a in n.attribute if a.name == "axis"), 1) for n in w_dq)
    a_cons = collections.Counter(c.op_type for n in a_dq for c in cons[n.output[0]])
    w_cons = collections.Counter(c.op_type for n in w_dq for c in cons[n.output[0]])
    quantized_nodes = sorted({c.name for n in dq for c in cons[n.output[0]]})
    conv_all = [n.name for n in g.node if n.op_type == "Conv"]
    conv_q = {c.name for n in a_dq for c in cons[n.output[0]] if c.op_type == "Conv"}
    matmul_all = [n.name for n in g.node if n.op_type == "MatMul"]
    return {
        "n_quantize_linear": len(q), "n_dequantize_linear": len(dq),
        "n_qdq_on_weights": len(w_dq), "n_qdq_on_activations": len(a_dq),
        "weight_dq_consumers": dict(w_cons), "activation_dq_consumers": dict(a_cons),
        "weight_granularity": dict(w_scale_sizes), "weight_axis": {str(k): v for k, v in w_axes.items()},
        "activation_granularity": dict(a_scale_sizes),
        "zero_points_all_zero": all(z is None or not np.any(z) for z in zps), "zero_point_dtypes": dict(dtypes),
        "n_conv": len(conv_all), "n_conv_quantized": len(conv_q),
        "conv_not_quantized": sorted(set(conv_all) - conv_q),
        "matmul_not_quantized": sorted(set(matmul_all) - set(quantized_nodes)),
        "n_nodes_total": len(g.node), "quantized_nodes": quantized_nodes,
    }


def activation_amax(model):
    """{tensor: amax} from the activation Q nodes (symmetric INT8: amax = 127 * scale)."""
    from onnx import numpy_helper
    init = {t.name: t for t in model.graph.initializer}
    out = {}
    for n in model.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] not in init and n.input[1] in init:
            s = numpy_helper.to_array(init[n.input[1]])
            if s.size == 1:
                out[n.input[0]] = float(s.reshape(-1)[0]) * 127.0
    return out


def strip_qdq_inputs(model, node_names):
    """Feed the given nodes their floating-point inputs: bypass the Q->DQ pairs in front of
    them (activations and weights) and drop Q/DQ nodes that no longer have consumers."""
    import onnx
    import onnx_graphsurgeon as gs
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    names, bypassed = set(node_names), 0
    for n in g.node:
        if n.name not in names:
            continue
        for k, inp in enumerate(n.input):
            dq = prod.get(inp)
            if dq is None or dq.op_type != "DequantizeLinear":
                continue
            q = prod.get(dq.input[0])
            if q is None or q.op_type != "QuantizeLinear":
                raise SystemExit(f"{n.name}: input {inp} is a DQ without Q (pre-quantized weight); cannot bypass")
            n.input[k] = q.input[0]
            bypassed += 1
    graph = gs.import_onnx(model)
    graph.cleanup().toposort()
    out = gs.export_onnx(graph)
    out.ir_version, out.producer_name, out.producer_version = model.ir_version, model.producer_name, model.producer_version
    del out.metadata_props[:]
    out.metadata_props.extend(model.metadata_props)
    onnx.checker.check_model(out)
    return out, bypassed


# ---------------------------------------------------------------- main
def quantize(src, variants, calib_list, n_calib, method, force, hist_device=None):
    import onnx
    import onnxruntime as ort
    import modelopt
    from modelopt.onnx.quantization import quantize as mo_quantize

    src = Path(src).resolve()
    stem = src.with_suffix("")
    outs = {v: Path(f"{stem}_{v}.onnx") for v in ("qdq", *DERIVED)}
    todo = [v for v in variants if force or not outs[v].exists() or not outs[v].with_suffix(".json").exists()]
    if not todo:
        print(f"{src.name}: {', '.join(outs[v].name for v in variants)} exist; nothing to do (--force to redo)")
        return []

    fp = onnx.load(str(src), load_external_data=False)
    det = detect_index(fp)
    post = postprocess_nodes(fp, det)
    files = read_calib_list(calib_list, n_calib)
    eps = (["cuda:0"] if "CUDAExecutionProvider" in ort.get_available_providers() else []) + ["cpu"]
    hist_device = hist_device or "cpu"
    base_rec = {
        "source_onnx": rel(src), "source_sha256": sha256_file(src),
        "tool": "NVIDIA Model Optimizer (modelopt.onnx.quantization.quantize, quantize_mode=int8)",
        "tool_versions": {"nvidia-modelopt": modelopt.__version__, "onnxruntime": ort.__version__,
                          "onnx": onnx.__version__},
        "precision": "INT8 (Q/DQ: QuantizeLinear/DequantizeLinear pairs, explicit quantization)",
        "weights": "per-channel (output-channel axis 0 of Conv weights), symmetric, INT8, zero point 0",
        "activations": "per-tensor, symmetric, INT8, zero point 0",
        "qdq_placement": "ModelOpt's TensorRT-oriented default placement: inputs of Conv (activation and "
                         "weight), both inputs of residual Add, Concat inputs (one shared scale per concat), "
                         "MaxPool and Resize inputs; no output quantization; attention MatMuls excluded "
                         "by ModelOpt (MHA with sequence length > 512 stays in high precision)",
        "high_precision_dtype": "fp32 in the ONNX (the TensorRT builder runs non-quantized layers in FP16)",
        "calibration": {
            "method": method,
            "detail": (f"KL-divergence (entropy) threshold per tensor, ORT EntropyCalibrater with "
                       f"{ENTROPY_BINS} bins over [-amax, amax] and {ENTROPY_QBINS} quantized bins "
                       f"(TensorRT EntropyCalibrator2 resolution)") if method == "entropy" else
                      "max |x| over the calibration set",
            "list": rel(calib_list), "list_sha256": sha256_file(calib_list), "n_images": len(files),
            "images": "VisDrone2019-DET train, seeded choice (random.Random(0).sample of the sorted listing)",
            "preprocessing": "scripts/common.py letterbox to 1x3x576x1024, pad 114, RGB/255 (as at inference)",
            "execution_providers": eps,
            "histograms": "per image on the GPU (torch, numpy's binning rule)" if hist_device == "cuda"
                          else "per image with numpy (ORT/ModelOpt code)",
        },
        "detect_module": f"/model.{det}/",
        "excluded_postprocess_nodes": post,
        "excluded_postprocess_reason": "end-to-end post-processing (box decode, score Sigmoid, TopK, "
                                       "GatherElements, ...) must see floating-point values; "
                                       "quantizing scores before TopK would reorder detections",
    }
    written = []

    # ---- _qdq: calibrate and quantize every eligible layer
    q_path = outs["qdq"]
    if force or not q_path.exists() or not q_path.with_suffix(".json").exists():
        if method == "entropy":
            patch_entropy_bins(ENTROPY_BINS, ENTROPY_QBINS)
            if hist_device == "cuda":
                patch_gpu_histograms()
        print(f"{src.name}: ModelOpt INT8, {method} calibration on {len(files)} images ({calib_list}), EPs {eps}")
        t0 = time.perf_counter()
        mo_quantize(str(src), quantize_mode="int8", calibration_data_reader=make_reader(files, fp.graph.input[0].name),
                    calibration_method=method, calibration_eps=eps, high_precision_dtype="fp32",
                    nodes_to_exclude=[re.escape(n) for n in post], output_path=str(q_path), log_level="WARNING")
        secs = time.perf_counter() - t0
        qm = onnx.load(str(q_path))
        amax = activation_amax(qm)
        q_path.with_suffix(".calib.json").write_text(json.dumps(amax, indent=1))
        rec = {**base_rec, "variant": "qdq", "output_onnx": rel(q_path), "output_sha256": sha256_file(q_path),
               "opset": max(o.version for o in qm.opset_import if o.domain in ("", "ai.onnx")),
               "ir_version": qm.ir_version, "seconds": round(secs, 1),
               "excluded_stride8_nodes": [], **qdq_summary(qm),
               "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        q_path.with_suffix(".json").write_text(json.dumps(rec, indent=2))
        written.append(q_path)
        print(f"wrote {rel(q_path)}: {rec['n_quantize_linear']} Q + {rec['n_dequantize_linear']} DQ, "
              f"{rec['n_conv_quantized']}/{rec['n_conv']} Conv quantized, {secs:.0f} s")

    # ---- derived variants (_qdq-s8, _qdq-cls): same scales, some Detect nodes fed in floating point
    for v, (select, reason) in DERIVED.items():
        if v not in variants:
            continue
        d_path = outs[v]
        if force or not d_path.exists() or not d_path.with_suffix(".json").exists():
            nodes = select(fp, det)
            qm = onnx.load(str(q_path))
            dm, bypassed = strip_qdq_inputs(qm, nodes)
            onnx.save(dm, str(d_path))
            rec = {**base_rec, "variant": v, "output_onnx": rel(d_path), "output_sha256": sha256_file(d_path),
                   "derived_from": rel(q_path), "derived_from_sha256": sha256_file(q_path),
                   "opset": max(o.version for o in dm.opset_import if o.domain in ("", "ai.onnx")),
                   "ir_version": dm.ir_version,
                   "excluded_fp_nodes": nodes, "qdq_inputs_bypassed": bypassed, "excluded_fp_reason": reason,
                   **({"excluded_stride8_nodes": nodes} if v == "qdq-s8" else {}), **qdq_summary(dm),
                   "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            d_path.with_suffix(".json").write_text(json.dumps(rec, indent=2))
            written.append(d_path)
            print(f"wrote {rel(d_path)}: bypassed {bypassed} Q/DQ inputs of {len(nodes)} nodes, "
                  f"{rec['n_quantize_linear']} Q + {rec['n_dequantize_linear']} DQ, "
                  f"{rec['n_conv_quantized']}/{rec['n_conv']} Conv quantized")
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", nargs="*", default=[], help="FP32 ONNX file(s)")
    ap.add_argument("--variants", nargs="+", choices=["qdq", *DERIVED], default=["qdq", *DERIVED])
    ap.add_argument("--calib", default=str(CALIB_LIST))
    ap.add_argument("--n", type=int, default=None, help="use only the first n calibration images (tests)")
    ap.add_argument("--method", choices=["entropy", "max"], default="entropy")
    ap.add_argument("--force", action="store_true", help="redo even if the outputs exist")
    ap.add_argument("--make-calib-list", action="store_true", help=f"rewrite {rel(CALIB_LIST)} and exit")
    ap.add_argument("--hist-device", choices=["cuda", "cpu"], default=None,
                    help="where calibration histograms are built (default cpu; cuda is experimental and slower)")
    ap.add_argument("--selftest", action="store_true", help="check the vectorized entropy search against ORT's")
    args = ap.parse_args()
    if args.make_calib_list:
        make_calib_list()
        return
    if args.selftest:
        selftest_entropy()
        return
    if not args.onnx:
        ap.error("--onnx is required")
    for f in args.onnx:
        variants = sorted(set(args.variants) | {"qdq"})   # derived variants need the _qdq file
        quantize(f, variants, Path(args.calib), args.n, args.method, args.force, args.hist_device)


if __name__ == "__main__":
    main()
