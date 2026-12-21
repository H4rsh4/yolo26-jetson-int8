"""Parameters and multiply-accumulates (MACs) of an ONNX graph at its static input,
counted on the deployed graph (what TensorRT is given).

  uv run --no-sync python scripts/laptop/count_macs.py                 # every models/onnx/*.onnx -> results/model_cost.csv
  uv run --no-sync python scripts/laptop/count_macs.py a.onnx b.onnx   # just print

Counted: Conv (with groups), ConvTranspose, Gemm, MatMul (batched, including the
activation x activation MatMuls inside attention), with shapes from ONNX shape
inference. Everything else (elementwise, Softmax, Resize, pooling, Q/DQ, Reshape,
TopK, ...) is ignored: it is a small share of the arithmetic and is not what
Ultralytics/thop count either. 1 MAC = 2 FLOPs; Ultralytics' "GFLOPs" is 2 x MACs.

Parameters: unique weight/bias tensors feeding a counted op, found by walking back
through DequantizeLinear/Transpose/Reshape/Cast to the initializer, so Q/DQ files
count their int8 weights once and not their scales. Activation x activation MatMul
operands are not parameters.

Output csv: file, params_M, gmacs (plus macs_conv_gmacs, macs_matmul_gmacs, weights
dtype and the input shape). The "file" column is the ONNX file name, so a row says
exactly which graph (COCO or VisDrone head) the number comes from.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT  # noqa: E402

PASS = {"DequantizeLinear", "QuantizeLinear", "Transpose", "Reshape", "Cast", "Identity", "Squeeze", "Unsqueeze", "Flatten"}


def count(path):
    m = onnx.load(str(path))
    m = shape_inference.infer_shapes(m)
    g = m.graph
    shp = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        d = vi.type.tensor_type.shape.dim
        if vi.type.tensor_type.HasField("shape") and all(x.HasField("dim_value") for x in d):
            shp[vi.name] = [x.dim_value for x in d]
    init = {i.name: i for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    for n in g.node:                      # Constant nodes act as initializers
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    init[n.output[0]] = a.t
    nelem = lambda t: int(np.prod(t.dims)) if t.dims else 1

    def weight_of(name):
        """Walk back through Q/DQ and reshapes to the initializer; None for a real activation."""
        seen = 0
        while name not in init and name in prod and prod[name].op_type in PASS and seen < 10:
            name, seen = prod[name].input[0], seen + 1
        return name if name in init and nelem(init[name]) > 1 else None

    macs = {"conv": 0, "matmul": 0}
    wnames, wdtype = set(), set()
    for n in g.node:
        t = n.op_type
        if t in ("Conv", "ConvTranspose"):
            out, w = shp[n.output[0]], shp[n.input[1]] if n.input[1] in shp else list(init[weight_of(n.input[1])].dims)
            grp = next((a.i for a in n.attribute if a.name == "group"), 1)
            if t == "Conv":               # weight [Cout, Cin/g, k...]
                macs["conv"] += int(np.prod(out)) * int(np.prod(w[1:]))
            else:                         # weight [Cin, Cout/g, k...]; each input element hits Cout/g * k outputs
                inp = shp[n.input[0]]
                macs["conv"] += int(np.prod(inp)) * int(np.prod(w[1:]))
            for i in n.input[1:3]:
                k = weight_of(i) if i else None
                if k:
                    wnames.add(k)
        elif t in ("MatMul", "Gemm"):
            a, b, o = shp[n.input[0]], shp[n.input[1]], shp[n.output[0]]
            if t == "Gemm":
                ta = next((x.i for x in n.attribute if x.name == "transA"), 0)
                K = a[0] if ta else a[1]
            else:
                K = a[-1]
            macs["matmul"] += int(np.prod(o)) * K
            for i in n.input[1:3]:
                k = weight_of(i) if i else None
                if k:
                    wnames.add(k)
    params = sum(nelem(init[k]) for k in wnames)
    dts = {onnx.TensorProto.DataType.Name(init[k].data_type) for k in wnames}
    inp = [shp[i.name] for i in g.input if i.name not in init]
    return {"file": Path(path).name, "params_M": params / 1e6, "gmacs": (macs["conv"] + macs["matmul"]) / 1e9,
            "conv_gmacs": macs["conv"] / 1e9, "matmul_gmacs": macs["matmul"] / 1e9,
            "weight_dtypes": "+".join(sorted(dts)), "input": "x".join(map(str, inp[0])) if inp else ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--dir", default=str(ROOT / "models" / "onnx"))
    ap.add_argument("--csv", default=str(ROOT / "results" / "model_cost.csv"))
    args = ap.parse_args()
    files = [Path(f) for f in args.files] or sorted(Path(args.dir).glob("*.onnx"))
    rows = []
    for f in files:
        r = count(f)
        rows.append(r)
        print(f"{r['file']:50s} params {r['params_M']:.3f} M  {r['gmacs']:.3f} GMACs (conv {r['conv_gmacs']:.3f}, "
              f"matmul {r['matmul_gmacs']:.3f})  {r['weight_dtypes']}  {r['input']}")
    if not args.files:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
