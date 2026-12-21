"""Quantization-aware fine-tuning (QAT) of a VisDrone YOLO26 checkpoint in the structure of a reference
explicit-quantization (Q/DQ) ONNX file: the M1-C structure (every Conv INT8 except the class
branch of the Detect head).

The deployed graph is fixed in advance: the reference Q/DQ ONNX that quantize_onnx.py made from the same
checkpoint (M1-C: models/onnx/yolo26l_vd30s<seed>_576x1024_qdq-cls.onnx, entropy-calibrated on
data/calib_train512.txt). QAT changes only weight values, and the export writes them back into that graph:
same nodes, same activation scales, same Q/DQ placement. Verify the built engine and measure latency separately.

What --sim graph simulates with PyTorch's fused kernels (default lean backend) or optionally ModelOpt:
  - Conv inputs: per-tensor symmetric INT8 with the reference file's activation scale (amax = 127 * scale),
    fixed during training, for exactly the Conv nodes that have an activation Q/DQ in the reference file;
  - Conv weights: per-output-channel symmetric INT8, amax = max |w| of the current weights (recomputed every
    step), which is what the export writes (per-channel max is unchanged by folding BatchNorm into the Conv);
  - every other activation Q/DQ of the reference (residual Adds, Concat inputs, the C2f/C3k2/C2PSA channel
    split, SPPF's MaxPool outputs, the attention product), each at its producer with the reference scale;
    in the reference each quantized tensor has one Q node that is its only reader, so this reproduces the graph.
    Checked with ONNX Runtime: the fake-quantized PyTorch model differs from the Q/DQ ONNX by about as much as
    ORT with and without its QDQ fusions differ from each other (rounding at bin edges).
  - --sim conv: Conv inputs and weights only (about half of the reference's activation Q/DQ for yolo26l);
    --sim none: the same fine-tune in floating point, the control for "QAT or just more fine-tuning".
  - The class branch and the training-only one-to-many head stay in floating point. BatchNorm statistics are
    frozen (eval mode) so the folded weights match what was trained.
Straight-through estimator with clipping (ModelOpt's default).

  # 1. small reference file (activation amax per Conv), so a GPU VM needs no 95 MB ONNX:
  uv run --no-sync python scripts/laptop/qat.py amax --ref models/onnx/yolo26l_vd30s0_576x1024_qdq-cls.onnx
  # 2. fine-tune (GCP: scripts/colab/run_qat.sh):
  uv run --no-sync python scripts/laptop/qat.py train --weights runs/train/l_vd_e30_s0_l4/weights/last.pt \\
      --ref models/onnx/yolo26l_vd30s0_576x1024_qdq-cls.amax.json --epochs 5 --lr0 1e-5 --seed 0 --batch 4 --no-val
  # 3. export: FP32 ONNX (export_onnx.py settings) and the Q/DQ ONNX = reference graph with the new weights:
  uv run --no-sync python scripts/laptop/qat.py export --weights runs/qat/<run>/weights/last.pt \\
      --ref models/onnx/yolo26l_vd30s0_576x1024_qdq-cls.onnx --name yolo26l_vd30s0qat --out-dir models/onnx/test/qat
  # 4. laptop TensorRT build and accuracy on the test-dev selection subset (never val for choices):
  uv run --no-sync python scripts/laptop/qat.py eval models/onnx/test/qat/yolo26l_vd30s0qat_576x1024_qdq-cls.onnx

Training: Ultralytics DetectionTrainer subclass that keeps the given (quantized) model instead of rebuilding it
from the yaml; AdamW at a fixed small lr0 (no warm-up, cosine to lrf * lr0), mosaic off, imgsz 1024, the
original runs' nominal batch (nbs 64). Per-epoch validation (fake-quantized EMA model) runs on the test-dev
selection subset (data/testdev_sel548.txt), so lr0 and the epoch count can be chosen without touching val.
Checkpoints (weights/last.pt) are plain Ultralytics checkpoints of the EMA weights (no quantizers), so
export_onnx.py, predict_val.py and check_onnx.py read them unchanged. No resume: a cut-off run starts again.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import ROOT, IN_H, IN_W, letterbox, load_rgb  # noqa: E402

PY = sys.executable
SEL_LIST = ROOT / "data" / "testdev_sel548.txt"
SEL_IMAGES = ROOT / "datasets" / "VisDrone" / "images" / "testdev_sel548"
SEL_GT = ROOT / "data" / "visdrone_testdev_sel548_coco.json"
QAT_DIR = ROOT / "models" / "onnx" / "test" / "qat"
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    p = Path(p).resolve()
    return p.relative_to(ROOT).as_posix() if ROOT in p.parents else str(p)


# ------------------------------------------------------------------------------------------- reference graph
def ref_amax(ref_onnx):
    """From a Q/DQ ONNX: {conv module name: activation amax} for Convs with an activation Q/DQ, and the set
    of Conv modules whose weight is quantized. Conv modules are named by their weight initializer
    (model.2.m.0.cv1.conv.weight -> model.2.m.0.cv1.conv), the PyTorch module path before BN folding."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(ref_onnx), load_external_data=False)
    g = m.graph
    init = {t.name: t for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    act, wq, fp = {}, [], []
    for n in g.node:
        if n.op_type != "Conv":
            continue
        a, w = prod.get(n.input[0]), prod.get(n.input[1])
        if w is not None and w.op_type == "DequantizeLinear":
            q = prod[w.input[0]]
            wname = q.input[0]
            wq.append(wname[: -len(".weight")])
        else:
            wname = n.input[1]
        mod = wname[: -len(".weight")]
        if a is not None and a.op_type == "DequantizeLinear":
            q = prod[a.input[0]]
            s = numpy_helper.to_array(init[q.input[1]])
            assert s.size == 1, f"{n.name}: activation scale is not per-tensor"
            act[mod] = float(s.reshape(-1)[0]) * 127.0
        else:
            fp.append(mod)
    extra, skipped = graph_points(g, init, prod)
    return {"reference_onnx": rel(ref_onnx), "reference_sha256": sha256_file(ref_onnx),
            "n_conv": len(act) + len(fp), "act_amax": act, "weight_quantized": sorted(wq), "conv_fp": sorted(fp),
            "graph_points": extra, "graph_points_not_simulated": skipped}


def scope_module(node_name):
    """PyTorch module path of an exported node from its scope name: /model.2/m.0/m/m.0/Add -> model.2.m.0.m.0
    (a scope part that extends the previous one, as m -> m.0 for a Sequential child, replaces it)."""
    path = []
    for part in node_name.strip("/").split("/")[:-1]:
        if path and part.startswith(path[-1] + "."):
            path[-1] = part
        else:
            path.append(part)
    return ".".join(path)


def graph_points(g, init, prod):
    """The activation Q/DQ of the reference graph that a Conv input quantizer does not reproduce: tensors that
    are quantized once (one Q node, its only consumer) and read by an Add, Concat, MaxPool or Resize. Each is
    located at its producer: a Conv module output (out), a residual Add (add), a channel split of a C2f/C3k2/
    C2PSA cv1 output (split), the attention product in Attention (attn_pv), or one MaxPool call in SPPF (pool)."""
    import collections
    from onnx import numpy_helper
    cons = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            cons[i].append(n)
    out, skipped = [], []
    for q in g.node:
        if q.op_type != "QuantizeLinear" or q.input[0] in init:
            continue
        t, p = q.input[0], prod.get(q.input[0])
        users = {u.op_type for d in cons[q.output[0]] for u in cons[d.output[0]]}
        if p is None or users <= {"Conv"}:
            continue                                   # graph input or Conv-only: Conv input quantizers
        amax = float(numpy_helper.to_array(init[q.input[1]]).reshape(-1)[0]) * 127.0
        e = {"tensor": t, "amax": amax, "users": sorted(users)}
        if len(cons[t]) != 1:
            skipped.append({**e, "why": "also read without Q/DQ (per-edge quantization)"})
            continue
        if p.op_type in ("Mul", "Conv"):
            conv = p if p.op_type == "Conv" else next(
                (prod[i] for i in p.input if prod.get(i) is not None and prod[i].op_type == "Conv"), None)
            if conv is None:
                skipped.append({**e, "why": f"{p.name}: Mul not after a Conv"})
                continue
            w, wdq = conv.input[1], prod.get(conv.input[1])
            if wdq is not None and wdq.op_type == "DequantizeLinear":
                w = prod[wdq.input[0]].input[0]
            mod = w[: -len(".conv.weight")] if w.endswith(".conv.weight") else w[: -len(".weight")]
            out.append({**e, "kind": "out", "module": mod})
        elif p.op_type == "Add":
            out.append({**e, "kind": "add", "module": scope_module(p.name), "node": p.name.rsplit("/", 1)[1]})
        elif p.op_type == "Split":
            out.append({**e, "kind": "split", "module": scope_module(p.name), "index": list(p.output).index(t),
                        "n_out": len(p.output)})
        elif p.op_type == "Reshape" and "/attn/" in p.name:
            out.append({**e, "kind": "attn_pv", "module": scope_module(p.name)})
        elif p.op_type == "MaxPool":
            parent, last = scope_module(p.name).rsplit(".", 1)
            m = re.match(r"^(\w+?)(?:_(\d+))?$", last)
            out.append({**e, "kind": "pool", "module": parent, "call": int(m.group(2) or 0)})
        else:
            skipped.append({**e, "why": f"producer {p.op_type} {p.name}"})
    return out, skipped


def load_ref(ref):
    """--ref: a Q/DQ ONNX (read directly) or the .amax.json written by `qat.py amax`."""
    ref = Path(ref)
    return json.loads(ref.read_text()) if ref.suffix == ".json" else ref_amax(ref)


# ------------------------------------------------------------------------------------------- quantized model
# ---- lean fake quantization (default backend): the same quantization as ModelOpt's INT8 TensorQuantizer
# (symmetric, scale = amax / 127, round half to even, clamp to [-128, 127], straight-through gradient inside the
# range), with PyTorch's fused fake_quantize kernels and none of its per-call Python overhead. Checked against
# ModelOpt on yolo26n: same outputs; about 2.4x (graph forward) faster.
import torch as _torch  # noqa: E402


def _fq_act(x, scale, zp):
    """Per-tensor INT8 fake quantization with PyTorch's fused kernel (straight-through gradient inside the range)."""
    if x.dtype == _torch.float32:
        return _torch.fake_quantize_per_tensor_affine(x, scale, zp, -128, 127)
    return _torch.fake_quantize_per_tensor_affine(x.float(), scale, zp, -128, 127).to(x.dtype)


def _fq_weight(w):
    """Per-output-channel INT8 fake quantization, scale = max |w| / 127 of the current (detached) weights."""
    scale = (w.detach().abs().amax(dim=tuple(range(1, w.dim()))) / 127.0).clamp_min(1e-12).float()
    zp = _torch.zeros(w.shape[0], dtype=_torch.int32, device=w.device)
    return _torch.fake_quantize_per_channel_affine(w.float(), scale, zp, 0, -128, 127).to(w.dtype)


class QAct(_torch.nn.Module):
    """Per-tensor INT8 fake quantization with a fixed amax (an activation Q/DQ of the reference graph)."""

    def __init__(self, amax):
        super().__init__()
        self.register_buffer("amax", _torch.tensor(float(amax), dtype=_torch.float32))
        self.register_buffer("scale", _torch.tensor([float(amax) / 127.0], dtype=_torch.float32))
        self.register_buffer("zp", _torch.zeros(1, dtype=_torch.int32))

    def forward(self, x):
        return _fq_act(x, self.scale, self.zp)


class QConv2d(_torch.nn.Conv2d):
    """Conv2d with fake-quantized input (qat_in: QAct or None) and per-output-channel weight (qat_wq), amax =
    max |w| of the current weights. Set on an existing Conv2d by changing its class: parameters and state_dict
    keys stay those of the float model (plus qat_in buffers)."""

    def forward(self, x):
        if getattr(self, "qat_in", None) is not None:
            x = self.qat_in(x)
        w = _fq_weight(self.weight) if getattr(self, "qat_wq", False) else self.weight
        return self._conv_forward(x, w, self.bias)


def quantize_lean(model, ref):
    """The lean backend of quantize_like: Conv inputs and weights of the reference's quantized Convs."""
    act, wq = ref["act_amax"], set(ref["weight_quantized"])
    mods = dict(model.named_modules())
    missing = sorted(n for n in set(act) | wq if not isinstance(mods.get(n), _torch.nn.Conv2d))
    if missing:
        raise SystemExit(f"reference Conv(s) not found in the model: {missing[:5]} ... ({len(missing)})")
    for name in set(act) | wq:
        m = mods[name]
        m.__class__ = QConv2d
        m.qat_in = QAct(act[name]) if name in act else None
        m.qat_wq = name in wq
    return len(act), len(wq)


def _fast_fake_quant(inputs, amax, num_bits=8, unsigned=False, narrow_range=True):
    """ModelOpt's integer fake quantization without its CUDA extension falls back, for every quantizer call, to a
    caught AttributeError and a function with two GPU-to-CPU syncs: about 12x the float forward time. Same math
    (scale = maxbound / amax, round half to even, clamp, divide), no sync; amax broadcasts (per-tensor or
    per-channel with kept dims). The backward (straight-through with clipping) stays ModelOpt's."""
    import torch
    dt = inputs.dtype
    maxb = float(2 ** (num_bits - 1 + int(unsigned)) - 1)
    minb = 0.0 if unsigned else (-maxb if narrow_range else -maxb - 1.0)
    scale = maxb / amax.float().clamp_min(1e-12)
    return (torch.clamp(torch.round(inputs.float() * scale), minb, maxb) / scale).to(dt)


def _patch_modelopt_fake_quant():
    from modelopt.torch.quantization import tensor_quant
    from modelopt.torch.quantization.extensions import get_cuda_ext
    if get_cuda_ext(raise_if_failed=False) is None and tensor_quant.fake_quant_impl is not _fast_fake_quant:
        tensor_quant.fake_quant_impl = _fast_fake_quant


def _tq(amax):
    if _BACKEND["name"] == "lean":
        return QAct(amax)
    import torch
    from modelopt.torch.quantization.config import QuantizerAttributeConfig
    from modelopt.torch.quantization.nn import TensorQuantizer
    q = TensorQuantizer(QuantizerAttributeConfig(num_bits=8, axis=None))
    q.amax = torch.tensor(amax, dtype=torch.float32)
    return q


_BACKEND = {"name": "lean"}


def _hook_out(m, inputs, output):                   # module-level functions: deepcopy (EMA) keeps them valid
    return m.qat_out_quantizer(output)


def _hook_split(m, inputs, output):
    import torch
    parts = list(output.chunk(m.qat_split_n, 1))
    for k, q in m.qat_split_quantizers.items():
        parts[int(k)] = q(parts[int(k)])
    return torch.cat(parts, 1)


def _patch_ultralytics():
    """Class-level forwards that add the reference graph's internal quantization points, only for instances
    that carry the qat_* quantizers (others run the original code)."""
    from ultralytics.nn.modules import block
    if getattr(block, "_qat_patched", False):
        return
    psa_fwd, attn_fwd, sppf_fwd = block.PSABlock.forward, block.Attention.forward, block.SPPF.forward

    def psa_forward(self, x):
        if not (self.add and hasattr(self, "qat_add1_quantizer")):
            return psa_fwd(self, x)
        x = self.qat_add1_quantizer(x + self.attn(x))
        return x + self.ffn(x)

    def attn_forward(self, x):
        if not hasattr(self, "qat_pv_quantizer"):
            return attn_fwd(self, x)
        B, C, H, W = x.shape
        N = H * W
        q, k, v = self.qkv(x).view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2)
        attn = ((q.transpose(-2, -1) @ k) * self.scale).softmax(dim=-1)
        x = self.qat_pv_quantizer((v @ attn.transpose(-2, -1)).view(B, C, H, W)) + self.pe(v.reshape(B, C, H, W))
        return self.proj(x)

    def sppf_forward(self, x):
        if not hasattr(self, "qat_pool_quantizers"):
            return sppf_fwd(self, x)
        y = [self.cv1(x)]
        for i in range(getattr(self, "n", 3)):
            z = self.m(y[-1])
            y.append(self.qat_pool_quantizers[str(i)](z) if str(i) in self.qat_pool_quantizers else z)
        y = self.cv2(torch.cat(y, 1))
        return y + x if getattr(self, "add", False) else y

    import torch
    block.PSABlock.forward, block.Attention.forward, block.SPPF.forward = psa_forward, attn_forward, sppf_forward
    block._qat_patched = True


def add_graph_points(model, ref):
    """Fake-quantize the reference graph's non-Conv quantization points (graph_points) in the PyTorch model."""
    from torch import nn
    _patch_ultralytics()
    mods = dict(model.named_modules())
    n = 0
    for e in ref.get("graph_points", []):
        m = mods.get(e["module"])
        if m is None:
            raise SystemExit(f"graph point {e['kind']} {e['tensor']}: no module {e['module']}")
        cls, kind = type(m).__name__, e["kind"]
        if kind == "add" and cls == "PSABlock" and e["node"] == "Add":
            m.qat_add1_quantizer = _tq(e["amax"])               # x + attn(x), inside the block
        elif kind == "out" or (kind == "add" and (cls in ("Bottleneck", "PSABlock"))):
            if hasattr(m, "qat_out_quantizer"):
                raise SystemExit(f"{e['module']}: two output quantization points")
            m.qat_out_quantizer = _tq(e["amax"])               # module output (Conv, Bottleneck, PSABlock Add_1)
            m.register_forward_hook(_hook_out)
        elif kind == "split":
            cv1 = m.cv1
            if not hasattr(cv1, "qat_split_quantizers"):
                cv1.qat_split_quantizers, cv1.qat_split_n = nn.ModuleDict(), e["n_out"]
                cv1.register_forward_hook(_hook_split)
            cv1.qat_split_quantizers[str(e["index"])] = _tq(e["amax"])
        elif kind == "attn_pv" and cls == "Attention":
            m.qat_pv_quantizer = _tq(e["amax"])
        elif kind == "pool" and cls == "SPPF":
            if not hasattr(m, "qat_pool_quantizers"):
                m.qat_pool_quantizers = nn.ModuleDict()
            m.qat_pool_quantizers[str(e["call"])] = _tq(e["amax"])
        else:
            raise SystemExit(f"graph point {kind} at {e['module']} ({cls}): not supported")
        n += 1
    return n


def quantize_like(model, ref, verbose=True, sim="graph", backend="lean"):
    """Insert fake quantizers into a float DetectionModel and configure them like the reference graph.
    sim="conv": Conv inputs and weights only; sim="graph": also every other activation Q/DQ of the reference
    (residual Adds, Concat inputs, channel splits, MaxPool, attention), so the forward pass computes what the
    deployed Q/DQ graph computes. Returns a summary dict. Quantizers not mapped to the reference are disabled."""
    import torch
    _BACKEND["name"] = backend
    if backend == "lean":
        n_in, n_w = quantize_lean(model, ref)
        n_g = add_graph_points(model, ref) if sim == "graph" else 0
        s = {"sim": sim, "backend": backend, "conv_inputs_quantized": n_in, "conv_weights_quantized": n_w,
             "graph_points_quantized": n_g, "graph_points_not_simulated": len(ref.get("graph_points_not_simulated", [])),
             "reference_conv": ref["n_conv"], "reference_conv_fp": len(ref["conv_fp"])}
        if verbose:
            print(f"quantizers (lean): {n_in} Conv inputs (fixed reference amax), {n_w} Conv weights (per-channel, "
                  f"dynamic), {n_g} other graph points; reference: {ref['n_conv']} Conv, {len(ref['conv_fp'])} left "
                  f"in floating point")
        return s
    import modelopt.torch.quantization as mtq
    cfg = {"quant_cfg": [{"quantizer_name": "*", "enable": False},
                         {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
                         {"quantizer_name": "*input_quantizer", "cfg": {"num_bits": 8, "axis": None}}],
           "algorithm": None}
    mtq.quantize(model, cfg, forward_loop=None)
    _patch_modelopt_fake_quant()
    act, wq = ref["act_amax"], set(ref["weight_quantized"])
    n_in = n_w = 0
    seen = set()
    for name, mod in model.named_modules():
        iq, wqz = getattr(mod, "input_quantizer", None), getattr(mod, "weight_quantizer", None)
        is_conv = isinstance(mod, torch.nn.Conv2d)
        for q in (iq, wqz, getattr(mod, "output_quantizer", None)):
            if q is not None:
                q.disable()
        if not is_conv or (name not in act and name not in wq):
            continue
        seen.add(name)
        if name in act:
            iq.amax = torch.tensor(act[name], dtype=torch.float32)
            iq.enable()
            n_in += 1
        if name in wq:
            if hasattr(wqz, "_amax"):
                delattr(wqz, "_amax")          # dynamic per-channel max of the current weights
            wqz.enable()
            n_w += 1
    missing = sorted((set(act) | wq) - seen)
    if missing:
        raise SystemExit(f"reference Conv(s) not found in the model: {missing[:5]} ... ({len(missing)})")
    n_g = add_graph_points(model, ref) if sim == "graph" else 0
    s = {"sim": sim, "backend": backend, "conv_inputs_quantized": n_in, "conv_weights_quantized": n_w, "graph_points_quantized": n_g,
         "graph_points_not_simulated": len(ref.get("graph_points_not_simulated", [])),
         "reference_conv": ref["n_conv"], "reference_conv_fp": len(ref["conv_fp"])}
    if verbose:
        print(f"quantizers: {n_in} Conv inputs (fixed reference amax), {n_w} Conv weights (per-channel, dynamic), "
              f"{n_g} other graph points ({s['graph_points_not_simulated']} not simulated); "
              f"reference: {ref['n_conv']} Conv, {len(ref['conv_fp'])} left in floating point")
    return s


def load_float_model(weights):
    from ultralytics.nn.tasks import load_checkpoint
    model, ckpt = load_checkpoint(str(weights))
    model = model.float()
    for p in model.parameters():
        p.requires_grad_(True)
    return model, ckpt


def plain_state(qmodel):
    """State dict of a quantized model without the quantizer entries (fits the float model)."""
    return {k: v for k, v in qmodel.state_dict().items() if "_quantizer" not in k and "qat_" not in k}


# ------------------------------------------------------------------------------------------- train
def train(args):
    import torch
    from torch import nn
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import LOGGER
    from ultralytics.utils.torch_utils import unwrap_model

    os.chdir(ROOT)  # Ultralytics resolves helper weights (AMP check) and the selection list relative to the cwd
    ref = load_ref(args.ref)
    model, ckpt = load_float_model(args.weights)
    template = deepcopy(model).cpu()                  # float model with the same modules, for checkpoints
    qsum = quantize_like(model, ref, sim=args.sim, backend=args.backend) if args.sim != "none" else \
        {"sim": "none", "note": "control: same fine-tune without quantizers"}
    name = args.name or f"{Path(args.weights).parent.parent.name}_qat_e{args.epochs}_lr{args.lr0:g}_s{args.seed}"
    # absolute: Ultralytics puts a relative project under its global runs_dir setting, which on this laptop
    # points into another project
    project = Path(args.project).resolve()
    project.mkdir(parents=True, exist_ok=True)
    data_yaml = project / f"{name}.data.yaml"
    data_yaml.write_text(
        f"path: {(ROOT / 'datasets' / 'VisDrone').as_posix()}\n"
        f"train: images/train\n"
        f"val: {SEL_LIST.as_posix()}   # test-dev selection subset: per-epoch numbers may choose lr0/epochs\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    freeze_bn = not args.train_bn

    class QATTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return model                               # keep the quantized model (no rebuild from the yaml)

        def _model_train(self):
            super()._model_train()
            if freeze_bn:                              # folded weights must match what was trained
                for m in self.model.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eval()

        def save_model(self):
            plain = deepcopy(template)
            plain.load_state_dict(plain_state(unwrap_model(self.ema.ema)), strict=True)
            plain = plain.half()
            for p in plain.parameters():
                p.requires_grad_(False)
            rec = {"epoch": self.epoch, "best_fitness": self.best_fitness, "model": None, "ema": plain,
                   "updates": self.ema.updates, "optimizer": None, "train_args": vars(self.args),
                   "train_metrics": {**self.metrics, **{"fitness": self.fitness}},
                   "train_results": self.read_results_csv(), "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "qat": {"reference": ref["reference_onnx"], "reference_sha256": ref["reference_sha256"],
                           "start_weights": rel(args.weights), **qsum}}
            self.wdir.mkdir(parents=True, exist_ok=True)
            torch.save(rec, self.last)
            if self.best_fitness == self.fitness:
                torch.save(rec, self.best)

        def final_eval(self):
            LOGGER.info("QAT: final validation skipped (score the exported Q/DQ engine with `qat.py eval`)")

        def validate(self):
            if args.no_val:                            # Ultralytics' rect-letterbox val, not the deployment one
                return self.metrics, 0.0
            return super().validate()

    def selection_eval(trainer, epoch):
        """Selection subset, deployment letterbox, score.py: the EMA model as trained (fake-quantized) and the
        same weights in floating point (drift). The fake-quantized number tracks the TensorRT INT8 engine."""
        if args.sel_eval == "off":
            return
        sel = Path(trainer.save_dir) / "selection"
        qm = unwrap_model(trainer.ema.ema) if epoch else model
        row = {"epoch": epoch}
        met = score_model(qm, sel / f"e{epoch}_{args.sim}.json", f"qat e{epoch} sim={args.sim}")
        row.update({f"{args.sim}_map50_95": met["map50_95"], f"{args.sim}_ap_small": met["ap_small"]})
        if args.sel_eval == "both" and args.sim != "none":
            fm = deepcopy(template).to(next(qm.parameters()).device)
            fm.load_state_dict(plain_state(qm), strict=True)
            met = score_model(fm, sel / f"e{epoch}_float.json", f"qat e{epoch} float")
            row.update({"float_map50_95": met["map50_95"], "float_ap_small": met["ap_small"]})
            del fm
        f = sel / "selection.csv"
        new_file = not f.exists()
        with open(f, "a") as fh:
            if new_file:
                fh.write(",".join(row) + "\n")
            fh.write(",".join(str(round(v, 3) if isinstance(v, float) else v) for v in row.values()) + "\n")
        LOGGER.info("QAT selection subset: " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in row.items()))

    overrides = dict(
        model=str(args.weights), data=str(data_yaml), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        seed=args.seed, deterministic=True, workers=args.workers, device=args.device, amp=args.amp, cache=False,
        optimizer=args.optimizer, lr0=args.lr0, lrf=args.lrf, cos_lr=True, warmup_epochs=0, weight_decay=args.weight_decay,
        mosaic=0.0, close_mosaic=0, nbs=args.nbs, fraction=args.fraction, project=str(project), name=name, exist_ok=False,
        plots=False, val=not args.no_val, save=True, pretrained=False,
    )
    if args.time:
        overrides["time"] = args.time
    t0 = time.time()
    trainer = QATTrainer(overrides=overrides)
    def hold_e2e_weights(tr):
        """YOLO26's E2ELoss weights the training-only one-to-many head against the deployed one-to-one head on
        a per-epoch schedule (0.8/0.2 at the start of a run, 0.1/0.9 at its end). A short fine-tune of a finished
        run would restart at 0.8/0.2; --e2e-weights final holds the end-of-training 0.1/0.9 throughout."""
        m = unwrap_model(tr.model)
        if getattr(m, "criterion", None) is None:
            m.criterion = m.init_criterion()
        c = m.criterion
        if args.e2e_weights == "final" and hasattr(c, "final_o2m"):
            c.o2m_copy = c.o2m = c.final_o2m
            c.o2o = c.total - c.o2m
        LOGGER.info(f"QAT: E2E loss weights one-to-many {getattr(c, 'o2m', None)}, one-to-one {getattr(c, 'o2o', None)}"
                    f" ({args.e2e_weights})")

    trainer.add_callback("on_pretrain_routine_end", hold_e2e_weights)
    trainer.add_callback("on_train_start", lambda tr: selection_eval(tr, 0))
    trainer.add_callback("on_fit_epoch_end", lambda tr: selection_eval(tr, tr.epoch + 1))
    trainer.train()
    run = Path(trainer.save_dir)
    rec = {"weights": rel(args.weights), "weights_sha256": sha256_file(args.weights), "reference": ref["reference_onnx"],
           "reference_sha256": ref["reference_sha256"], "quantizers": qsum, "freeze_bn": freeze_bn,
           "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"},
           "train_overrides": overrides, "wall_clock_s": round(time.time() - t0, 1),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "torch": torch.__version__, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (run / "qat_record.json").write_text(json.dumps(rec, indent=2))
    print(f"\nQAT done in {rec['wall_clock_s'] / 60:.1f} min: {run / 'weights' / 'last.pt'}")


# ------------------------------------------------------------------------------------------- export
def weight_scales(w):
    """Per-output-channel symmetric INT8 scale, max |w| / 127 (ModelOpt's weight calibration)."""
    import numpy as np
    return (np.abs(w.reshape(w.shape[0], -1)).max(axis=1) / 127.0).astype(np.float32)


def swap_weights(ref_qdq, fp_onnx, out_path):
    """The reference Q/DQ graph with the initializers of a new FP32 export (same export settings, same names)
    and per-channel weight scales recomputed from the new weights. Activation scales stay as they are."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    q = onnx.load(str(ref_qdq))
    f = onnx.load(str(fp_onnx))
    new = {t.name: numpy_helper.to_array(t) for t in f.graph.initializer}
    qi = {t.name: i for i, t in enumerate(q.graph.initializer)}
    replaced, missing, changed = 0, [], 0
    for name, arr in new.items():
        if name not in qi:
            missing.append(name)
            continue
        old = numpy_helper.to_array(q.graph.initializer[qi[name]])
        if old.shape != arr.shape or old.dtype != arr.dtype:
            raise SystemExit(f"initializer {name}: {old.shape} {old.dtype} in the reference, {arr.shape} {arr.dtype} new")
        changed += int(not np.array_equal(old, arr))
        q.graph.initializer[qi[name]].CopyFrom(numpy_helper.from_array(arr, name))
        replaced += 1
    # weight Q nodes: FP32 weight initializer -> Q(scale) -> DQ -> Conv
    scale_diff, n_w, zero_ch = [], 0, 0
    for n in q.graph.node:
        if n.op_type != "QuantizeLinear" or n.input[0] not in new:
            continue
        w = new[n.input[0]]
        s_old = numpy_helper.to_array(q.graph.initializer[qi[n.input[1]]])
        s = weight_scales(w)
        if s_old.shape != s.shape:
            raise SystemExit(f"{n.input[1]}: scale shape {s_old.shape} in the reference, {s.shape} computed")
        zero = s == 0
        if zero.any():                      # all-zero channel: keep the reference's scale (any positive value works)
            zero_ch += int(zero.sum())
            s = np.where(zero, s_old, s).astype(np.float32)
        scale_diff.append(float(np.max(np.abs(s - s_old) / np.maximum(np.abs(s_old), 1e-12))))
        q.graph.initializer[qi[n.input[1]]].CopyFrom(numpy_helper.from_array(s.astype(s_old.dtype), n.input[1]))
        n_w += 1
    onnx.checker.check_model(q)
    onnx.save(q, str(out_path))
    return {"initializers_replaced": replaced, "initializers_changed": changed,
            "new_initializers_not_in_reference": missing, "weight_scales_recomputed": n_w,
            "weight_scale_max_rel_change": max(scale_diff) if scale_diff else None,
            "zero_weight_channels": zero_ch}


def compare_with_reference(new_qdq, ref_qdq):
    """Same nodes, same Q/DQ placement, same activation scales: report what differs."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    a, b = onnx.load(str(new_qdq)), onnx.load(str(ref_qdq))
    same_nodes = [(n.op_type, list(n.input), list(n.output)) for n in a.graph.node] == \
                 [(n.op_type, list(n.input), list(n.output)) for n in b.graph.node]
    ia = {t.name: numpy_helper.to_array(t) for t in a.graph.initializer}
    ib = {t.name: numpy_helper.to_array(t) for t in b.graph.initializer}
    act_scales = [n.input[1] for n in b.graph.node if n.op_type == "QuantizeLinear" and n.input[0] not in ib]
    act_same = all(np.array_equal(ia[s], ib[s]) for s in act_scales)
    w_scales = [n.input[1] for n in b.graph.node if n.op_type == "QuantizeLinear" and n.input[0] in ib]
    w_rel = max((float(np.max(np.abs(ia[s] - ib[s]) / np.maximum(np.abs(ib[s]), 1e-12))) for s in w_scales), default=0.0)
    return {"same_nodes_and_edges": same_nodes, "activation_scales_identical": act_same,
            "n_activation_scales": len(act_scales), "n_weight_scales": len(w_scales),
            "weight_scale_max_rel_diff": w_rel}


def match_dets(a, b, iou_thr=0.5):
    """Greedy same-class IoU matching of detection rows [x1, y1, x2, y2, score, cls] (a in score order).
    Returns (share of a matched, share of b matched, mean |score difference| over matches)."""
    import numpy as np
    used, diffs = np.zeros(len(b), bool), []
    for r in a:
        if not len(b):
            break
        x1, y1 = np.maximum(r[0], b[:, 0]), np.maximum(r[1], b[:, 1])
        x2, y2 = np.minimum(r[2], b[:, 2]), np.minimum(r[3], b[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        iou = inter / ((r[2] - r[0]) * (r[3] - r[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-9)
        iou[(b[:, 5] != r[5]) | used] = 0
        j = int(np.argmax(iou))
        if iou[j] >= iou_thr:
            used[j] = True
            diffs.append(abs(float(r[4] - b[j, 4])))
    n = len(diffs)
    return (n / len(a) if len(a) else 1.0, n / len(b) if len(b) else 1.0, float(np.mean(diffs)) if n else None)


def ort_agreement(qdq_onnx, weights, ref, images, conf=0.25, sim="graph", backend="lean"):
    """ONNX Runtime (CPU) on the exported Q/DQ file against (1) the PyTorch fake-quantized model, the
    simulation the fine-tune trained, and (2) the PyTorch float model, the size of the quantization effect.
    Detections above `conf`, matched by class and IoU >= 0.5. (1) differs only by the Q/DQ the fine-tune does
    not simulate (Add, Concat, MaxPool, Resize) and rounding at bin edges, so it should agree better than (2)."""
    import numpy as np
    import onnxruntime as ort
    import torch
    fmodel, _ = load_float_model(weights)
    fmodel.eval()
    qmodel = deepcopy(fmodel)
    quantize_like(qmodel, ref, verbose=False, sim=sim, backend=backend)
    qmodel.eval()
    sess = ort.InferenceSession(str(qdq_onnx), providers=["CPUExecutionProvider"])
    rows = []
    for img in images:
        x, _ = letterbox(load_rgb(img))
        y_o = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0][0]
        with torch.inference_mode():
            y_q, y_f = qmodel(x)[0][0].numpy(), fmodel(x)[0][0].numpy()
        keep = lambda y: y[y[:, 4] >= conf][np.argsort(-y[y[:, 4] >= conf][:, 4])]  # noqa: E731
        a, q, f = keep(y_o), keep(y_q), keep(y_f)
        mq, mf = match_dets(a, q), match_dets(a, f)
        rows.append({"image": Path(img).name, "n_ort_qdq": int(len(a)), "n_torch_fakequant": int(len(q)),
                     "n_torch_float": int(len(f)),
                     "vs_fakequant_matched": [round(mq[0], 3), round(mq[1], 3)], "vs_fakequant_score_diff": mq[2],
                     "vs_float_matched": [round(mf[0], 3), round(mf[1], 3)], "vs_float_score_diff": mf[2]})
        print(f"  {Path(img).name}: ORT Q/DQ {len(a)} dets >= {conf}; vs PyTorch fake-quant {len(q)}: matched "
              f"{mq[0]:.0%}/{mq[1]:.0%}, mean |score diff| {mq[2] if mq[2] is None else round(mq[2], 4)}; "
              f"vs PyTorch float {len(f)}: matched {mf[0]:.0%}/{mf[1]:.0%}, mean |score diff| "
              f"{mf[2] if mf[2] is None else round(mf[2], 4)}")
    return rows


def export(args):
    from export_onnx import export as export_fp, structure
    ref_qdq = Path(args.ref)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / f"{args.name}_{IN_H}x{IN_W}.onnx"
    if not fp.exists():
        export_fp(args.weights, args.name, out_dir)
    # the reference's own FP32 source must have the same graph (export settings, model, opset)
    ref_rec = json.loads(ref_qdq.with_suffix(".json").read_text()) if ref_qdq.with_suffix(".json").exists() else {}
    src = ROOT / ref_rec["source_onnx"] if ref_rec.get("source_onnx") else None
    if src is not None and src.exists():
        sa, sb = structure(fp), structure(src)
        diff = [k for k in sa if k not in ("export_args",) and sa[k] != sb[k]]
        if diff:
            raise SystemExit(f"{fp.name} and the reference's source {src.name} differ in {diff}: not the same graph")
        print(f"same graph as the reference's source {rel(src)}")
    suffix = ref_qdq.stem.split(f"_{IN_H}x{IN_W}", 1)[1]          # e.g. _qdq-cls
    out = out_dir / f"{args.name}_{IN_H}x{IN_W}{suffix}.onnx"
    res = swap_weights(ref_qdq, fp, out)
    cmp = compare_with_reference(out, ref_qdq)
    print(f"wrote {rel(out)}: {res['initializers_replaced']} initializers from {fp.name} "
          f"({res['initializers_changed']} changed), {res['weight_scales_recomputed']} weight scales recomputed "
          f"(max relative change {res['weight_scale_max_rel_change']:.3g}); same nodes {cmp['same_nodes_and_edges']}, "
          f"activation scales identical {cmp['activation_scales_identical']}")
    imgs = [ROOT / "data" / "frame_1920x1080.png"] + sorted(SEL_IMAGES.glob("*.jpg"))[: args.check_images]
    agree = ort_agreement(out, args.weights, ref_amax(ref_qdq), [i for i in imgs if Path(i).exists()], sim=args.sim,
                          backend=args.backend) \
        if args.check_images >= 0 else []
    from quantize_onnx import qdq_summary
    import onnx
    summ = qdq_summary(onnx.load(str(out)))
    summ.pop("quantized_nodes", None)
    rec = {"variant": f"qat{suffix}", "output_onnx": rel(out), "output_sha256": sha256_file(out),
           "weights": rel(args.weights), "weights_sha256": sha256_file(args.weights),
           "fp32_onnx": rel(fp), "fp32_sha256": sha256_file(fp),
           "derived_from": rel(ref_qdq), "derived_from_sha256": sha256_file(ref_qdq),
           "method": "reference Q/DQ graph with the fine-tuned weights; activation scales unchanged; per-channel "
                     "weight scales max|w|/127 of the new (BN-folded) weights",
           **res, "comparison_with_reference": cmp, "ort_vs_pytorch_fakequant": agree, **summ,
           "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out.with_suffix(".json").write_text(json.dumps(rec, indent=2))
    return out


# ------------------------------------------------------------------------------------------- laptop TensorRT
def gpu_free_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def wait_gpu(need_mib, what):
    """Another agent builds engines on the same laptop GPU: wait until enough memory is free."""
    for i in range(60):
        free = gpu_free_mib()
        if free is None or free >= need_mib:
            return
        print(f"  {what}: GPU has {free} MiB free, waiting for {need_mib} (another job is using it)", flush=True)
        time.sleep(30)
    raise SystemExit(f"{what}: GPU memory stayed below {need_mib} MiB for 30 min")


def run(cmd, tries=3, need_mib=2500, what="TensorRT"):
    cmd = [str(c) for c in cmd]
    for t in range(1, tries + 1):
        wait_gpu(need_mib, what)
        print("$", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode == 0:
            return
        print(f"  failed ({r.returncode}), try {t}/{tries}; retrying in 60 s (GPU shared with another job)")
        time.sleep(60)
    raise SystemExit(f"failed: {' '.join(cmd)}")


def evaluate(args):
    out = Path(args.out)
    eng_dir, pred_dir = out / "engines", out / "predictions"
    eng_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    scores = out / "scores.csv"
    rows = []
    for onnx_path in map(Path, args.onnx):
        prec = "int8" if "_qdq" in onnx_path.stem else "fp16"
        eng = eng_dir / f"{onnx_path.stem}_{prec}.engine"
        pred = pred_dir / f"{eng.stem}.json"
        if not pred.with_suffix(".metrics.json").exists():
            if not eng.exists():
                run([PY, "scripts/board/build_engine.py", "--onnx", onnx_path, "--precision", prec, "--out", eng,
                     "--timing-cache", eng_dir / "timing_qat.cache", "--records-dir", eng_dir / "records"])
            if not pred.exists():
                run([PY, "scripts/board/eval_trt.py", "--engine", eng, "--images", args.images, "--out", pred,
                     "--expect-images", 548, "--session", "qat", "--board", "laptop-rtx4060"], need_mib=1500)
            run([PY, "scripts/laptop/score.py", pred, "--gt", args.gt, "--label", f"qat eval {eng.stem}",
                 "--csv", scores], need_mib=0, what="score")
        met = json.loads(pred.with_suffix(".metrics.json").read_text())
        recf = eng_dir / "records" / f"{eng.stem}.build.json"
        if not recf.exists():
            recf = eng.with_suffix(".build.json")
        b = json.loads(recf.read_text()) if recf.exists() else {}
        rows.append((eng.stem, met, b))
    print(f"\n{'engine (test-dev selection subset, laptop TensorRT)':58} {'mAP50-95':>8} {'mAP50':>6} {'AP_S':>6} "
          f"{'INT8 share':>10} {'conv int8':>9}")
    for stem, met, b in rows:
        c = b.get("conv_layers") or {}
        print(f"{stem:58} {met['map50_95']:8.2f} {met['map50']:6.2f} {met['ap_small']:6.2f} "
              f"{str(b.get('int8_share')):>10} {str(c.get('int8')) + '/' + str(c.get('total')):>9}")


# ------------------------------------------------------------------------------------------- PyTorch accuracy
def image_files(images):
    """Images of a folder; for the selection subset, its list file when the copied folder is absent (GPU VM)."""
    images = Path(images)
    if not images.is_dir() and images == SEL_IMAGES:
        return [ROOT / line.strip() for line in SEL_LIST.read_text().splitlines() if line.strip()]
    return sorted(p for p in images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def score_model(model, out_json, label, images=SEL_IMAGES, gt=SEL_GT, dev=None):
    """Detections of a PyTorch model on a folder of images with the deployment letterbox, written in the
    board's COCO format and scored by score.py; returns the metrics dict."""
    import torch
    from common import decode, to_coco
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    was_training = model.training
    model.eval()
    from concurrent.futures import ThreadPoolExecutor
    files = image_files(images)
    dets = []

    pool = ThreadPoolExecutor(8)                       # JPEG decode in threads; letterbox on the device (as eval_trt.py)
    for f, img in pool.map(lambda f: (f, load_rgb(f)), files):
        h0, w0 = img.shape[:2]
        with torch.inference_mode():
            x, (r, top, left) = letterbox(img.to(dev))
            y = model(x)[0].float().cpu()
        xyxy, sc, c = decode(y[0], r, top, left, h0, w0, 0.001)
        dets += to_coco(f.stem, xyxy, sc, c)
    pool.shutdown()
    model.train(was_training)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(dets))
    r = subprocess.run([PY, str(ROOT / "scripts" / "laptop" / "score.py"), str(out_json), "--gt", str(gt), "--label",
                        label, "--csv", str(out_json.parent / "scores.csv")], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"score.py failed: {r.stdout[-2000:]} {r.stderr[-2000:]}")
    return json.loads(out_json.with_suffix(".metrics.json").read_text())


def predict(args):
    """Accuracy of a checkpoint in PyTorch, fake-quantized like the reference (--sim graph|conv) or in floating
    point (--sim none), with the deployment letterbox and score.py: the same evaluator as `eval`, so a training
    run can be judged against its own epoch 0 without building engines."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_float_model(args.weights)
    if args.sim != "none":
        quantize_like(model, load_ref(args.ref), sim=args.sim, backend=args.backend)
    model = model.eval().to(dev)
    if dev == "cuda":
        wait_gpu(2000, "predict")
    met = score_model(model, Path(args.out) / f"{args.name}.json", f"qat predict {args.name} sim={args.sim}",
                      args.images, args.gt, dev)
    print(f"{args.name} (PyTorch, sim={args.sim}): mAP50-95 {met['map50_95']:.2f}  mAP50 {met['map50']:.2f}  "
          f"AP_S {met['ap_small']:.2f}")


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("amax", help="write <ref stem>.amax.json (activation amax per Conv) next to a Q/DQ ONNX")
    a.add_argument("--ref", required=True, nargs="+")

    t = sub.add_parser("train", help="QAT fine-tune")
    t.add_argument("--weights", required=True, help="starting checkpoint (the 30-epoch last.pt)")
    t.add_argument("--ref", required=True, help="reference Q/DQ ONNX or its .amax.json")
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--lr0", type=float, default=1e-5)
    t.add_argument("--optimizer", default="AdamW", help="Ultralytics optimizer name (AdamW as the original runs, or SGD)")
    t.add_argument("--lrf", type=float, default=0.1, help="final lr = lrf * lr0 (cosine)")
    t.add_argument("--weight-decay", type=float, default=0.0005)
    t.add_argument("--nbs", type=int, default=64, help="nominal batch (gradient accumulation to it), as in the original runs")
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--imgsz", type=int, default=1024)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="0")
    t.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                   help="mixed precision (fake quantization then runs in FP16; --no-amp for FP32)")
    t.add_argument("--fraction", type=float, default=1.0, help="share of the train set (smoke tests)")
    t.add_argument("--time", type=float, default=None, help="hours; overrides epochs (smoke tests)")
    t.add_argument("--train-bn", action="store_true", help="update BatchNorm statistics (default: frozen)")
    t.add_argument("--sim", choices=["graph", "conv", "none"], default="graph",
                   help="graph: every activation Q/DQ of the reference (default); conv: Conv inputs and weights only; "
                        "none: the same fine-tune in floating point (control)")
    t.add_argument("--no-val", action="store_true", help="skip Ultralytics' own val (its rect letterbox differs "
                   "from deployment; the selection evaluation below is the one to read)")
    t.add_argument("--backend", choices=["lean", "modelopt"], default="lean",
                   help="fake quantization: lean (default, same math as ModelOpt, faster) or ModelOpt's TensorQuantizer")
    t.add_argument("--e2e-weights", choices=["final", "schedule"], default="final",
                   help="final: hold the one-to-many/one-to-one loss weights at their end-of-training 0.1/0.9 "
                        "(default); schedule: Ultralytics' per-epoch schedule restarted at 0.8/0.2")
    t.add_argument("--sel-eval", choices=["both", "quant", "off"], default="both",
                   help="after each epoch (and before the first): the test-dev selection subset with the deployment "
                        "letterbox, fake-quantized and (both) in floating point, into <run>/selection/selection.csv")
    t.add_argument("--name", default=None)
    t.add_argument("--project", default=str(ROOT / "runs" / "qat"))

    e = sub.add_parser("export", help="FP32 ONNX + reference Q/DQ graph with the fine-tuned weights")
    e.add_argument("--weights", required=True)
    e.add_argument("--ref", required=True, help="reference Q/DQ ONNX (the M1-C file of the same seed)")
    e.add_argument("--name", required=True, help="output stem, e.g. yolo26l_vd30s0qat")
    e.add_argument("--out-dir", default=str(QAT_DIR))
    e.add_argument("--check-images", type=int, default=3, help="test-dev images for the ORT check (-1: none)")
    e.add_argument("--backend", choices=["lean", "modelopt"], default="lean",
                   help="fake quantization: lean (default, same math as ModelOpt, faster) or ModelOpt's TensorQuantizer")
    e.add_argument("--sim", choices=["graph", "conv"], default="graph", help="simulation compared with ONNX Runtime")

    v = sub.add_parser("eval", help="laptop TensorRT build + accuracy on the test-dev selection subset")
    v.add_argument("onnx", nargs="+")
    v.add_argument("--images", default=str(SEL_IMAGES))
    v.add_argument("--gt", default=str(SEL_GT))
    v.add_argument("--out", default=str(QAT_DIR / "laptop_trt"))

    r = sub.add_parser("predict", help="PyTorch accuracy (fake-quantized or float) on the selection subset")
    r.add_argument("--weights", required=True)
    r.add_argument("--ref", default=None, help="reference Q/DQ ONNX or .amax.json (not needed for --sim none)")
    r.add_argument("--backend", choices=["lean", "modelopt"], default="lean",
                   help="fake quantization: lean (default, same math as ModelOpt, faster) or ModelOpt's TensorQuantizer")
    r.add_argument("--sim", choices=["graph", "conv", "none"], default="graph")
    r.add_argument("--name", required=True)
    r.add_argument("--images", default=str(SEL_IMAGES))
    r.add_argument("--gt", default=str(SEL_GT))
    r.add_argument("--out", default=str(QAT_DIR / "pytorch"))

    args = ap.parse_args()
    if args.cmd == "predict":
        predict(args)
    elif args.cmd == "amax":
        for r in args.ref:
            rec = ref_amax(r)
            out = Path(r).with_suffix(".amax.json")
            out.write_text(json.dumps(rec, indent=1))
            print(f"wrote {rel(out)}: {len(rec['act_amax'])} Conv inputs, {len(rec['weight_quantized'])} Conv weights "
                  f"quantized, {len(rec['conv_fp'])} Conv in floating point")
    elif args.cmd == "train":
        train(args)
    elif args.cmd == "export":
        export(args)
    elif args.cmd == "eval":
        evaluate(args)


if __name__ == "__main__":
    main()
