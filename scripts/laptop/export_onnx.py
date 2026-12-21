"""Export YOLO26 checkpoints to static ONNX at 1 x 3 x 576 x 1024 for the board.

  .venv\\Scripts\\python scripts\\laptop\\export_onnx.py                       # COCO weights n, s, m, l
  .venv\\Scripts\\python scripts\\laptop\\export_onnx.py --weights runs\\train\\l_vd_e50_s0_a100\\weights\\last.pt
  .venv\\Scripts\\python scripts\\laptop\\export_onnx.py --weights runs\\train\\m_vd_e5_s0\\weights\\last.pt --name yolo26m_vd1s0 --out-dir models\\onnx\\test
  .venv\\Scripts\\python scripts\\laptop\\export_onnx.py --compare models\\onnx\\test\\yolo26m_576x1024.onnx models\\onnx\\yolo26m_576x1024.onnx

Writes <out-dir>/<name>_576x1024.onnx (default out-dir models/onnx) and updates
<out-dir>/manifest.json (source weights path and sha256, input/output shapes,
opset, and the parameter count and GMACs of the deployed ONNX graph from
count_macs.py; the .pt-based counts, which include the training-only
one-to-many head, are kept under pt_* keys). Existing entries are not rewritten.
FP32 ONNX; the board builds the FP16 engine from it, and quantize_onnx.py makes
the Q/DQ (INT8) ONNX from it.

Name: the COCO checkpoints keep their stem (yolo26m). A VisDrone run folder
runs/train/<x>_vd_e<E>_s<seed>[_a100] gives yolo26<x>_vd<E>s<seed>, the
contract's name (e.g. yolo26l_vd50s0_576x1024.onnx); --name overrides.

Export settings (identical for every file, the COCO-weight files included):
Ultralytics export, format onnx, imgsz (576, 1024), batch 1, dynamic False,
simplify True (onnxslim), opset 17, half False, nms False (YOLO26's end-to-end
one-to-one head with its TopK selection in the graph), device cpu.
The checkpoint is copied to a temporary folder first, so the export never
writes next to the weights (runs/train and weights/ stay untouched).
"""
import argparse
import collections
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, IN_H, IN_W  # noqa: E402

import onnx  # noqa: E402

OPSET = 17
EXPORT_ARGS = dict(format="onnx", imgsz=(IN_H, IN_W), batch=1, dynamic=False, simplify=True,
                   opset=OPSET, half=False, nms=False, device="cpu")
RUN_RE = re.compile(r"^(?P<x>[nsmlx])_vd_e(?P<ep>\d+)_s(?P<seed>\d+)(?:_.*)?$")


def shape_of(vi):
    return [d.dim_value if d.dim_value else d.dim_param for d in vi.type.tensor_type.shape.dim]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if ROOT in p.parents else str(p)


def default_name(weights):
    """yolo26<x>_vd<E>s<seed> for runs/train/<x>_vd_e<E>_s<seed>[_...]/weights/*.pt, else the file stem."""
    w = Path(weights)
    m = RUN_RE.match(w.parent.parent.name) if w.parent.name == "weights" else None
    if m:
        return f"yolo26{m['x']}_vd{m['ep']}s{m['seed']}"
    return w.stem


def onnx_name(name):
    return f"{name}_{IN_H}x{IN_W}.onnx"


def export(weights, name, out_dir=None):
    from ultralytics import YOLO
    weights = Path(weights)
    out_dir = Path(out_dir) if out_dir else ROOT / "models" / "onnx"
    dst = out_dir / onnx_name(name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="export_onnx_") as tmp:
        w_tmp = Path(tmp) / weights.name
        shutil.copy2(weights, w_tmp)
        model = YOLO(str(w_tmp))
        n_params = sum(p.numel() for p in model.model.parameters())
        try:
            from ultralytics.utils.torch_utils import get_flops
            gflops = get_flops(model.model, imgsz=[IN_H, IN_W])
        except Exception:
            gflops = None
        f = model.export(**EXPORT_ARGS)
        shutil.move(str(f), dst)
        names = model.names
    m = onnx.load(str(dst))
    cost = deployed_cost(dst)
    rec = {
        "file": dst.name, "weights": rel(weights), "weights_sha256": sha256_file(weights),
        "sha256": sha256_file(dst), "bytes": dst.stat().st_size,
        "opset": OPSET, "inputs": {i.name: shape_of(i) for i in m.graph.input},
        "outputs": {o.name: shape_of(o) for o in m.graph.output},
        # Deployed graph (what TensorRT is given), counted by count_macs.py; the COCO entries'
        # params/gflops came from the .pt, which still holds the training-only one-to-many head.
        "params": round(cost["params_M"] * 1e6) if cost else None,
        "gmacs_at_input": cost["gmacs"] if cost else None,
        "gflops_at_input": 2 * cost["gmacs"] if cost else None,
        "cost_source": "scripts/laptop/count_macs.py count() on this ONNX graph (1 MAC = 2 FLOPs)"
                       if cost else "count_macs.py unavailable: not counted",
        "pt_params_incl_one2many_head": n_params, "pt_gflops_incl_one2many_head": gflops,
        "nc": len(names), "names": names, "n_nodes": len(m.graph.node),
        "export_args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in EXPORT_ARGS.items()},
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    update_manifest(dst, rec)
    print(f"{rel(dst)}: in {rec['inputs']} out {rec['outputs']} deployed params {rec['params']} "
          f"GMACs {rec['gmacs_at_input']}")
    return dst


def deployed_cost(path):
    """Parameters and MACs of the deployed ONNX graph, from the Analysis agent's count_macs.py."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from count_macs import count
        return count(path)
    except Exception as e:  # keep exports working if that script changes
        print(f"note: count_macs.py failed ({e!r}); params/MACs left out of the manifest entry")
        return None


def update_manifest(onnx_path, rec):
    """Insert or replace the entry of onnx_path in the manifest.json next to it."""
    man_path = Path(onnx_path).parent / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    man[Path(onnx_path).name] = rec
    man_path.write_text(json.dumps(man, indent=2))


def structure(path):
    """Graph structure, independent of weight values: IR/opset, I/O shapes, node and op counts,
    initializer shapes, and the node op-type sequence in topological order."""
    m = onnx.load(str(path))
    g = m.graph
    return {
        "ir_version": m.ir_version, "opset": {o.domain or "ai.onnx": o.version for o in m.opset_import},
        "inputs": {i.name: shape_of(i) for i in g.input}, "outputs": {o.name: shape_of(o) for o in g.output},
        "n_nodes": len(g.node), "op_types": dict(sorted(collections.Counter(n.op_type for n in g.node).items())),
        "n_initializers": len(g.initializer),
        "initializer_shapes": sorted(tuple(t.dims) for t in g.initializer),
        "op_sequence": [n.op_type for n in g.node],
        "export_args": next((p.value for p in m.metadata_props if p.key == "args"), None),
    }


def compare(a, b):
    """Print whether two ONNX files have the same structure; return True if they do."""
    sa, sb = structure(a), structure(b)
    same = True
    for k in sa:
        eq = sa[k] == sb[k]
        same &= eq
        shown = sa[k] if k not in ("initializer_shapes", "op_sequence") else f"{len(sa[k])} entries"
        print(f"  {'same' if eq else 'DIFF'}  {k}: {shown}" + ("" if eq else f"  vs  {sb[k]}"))
    print(f"{'SAME STRUCTURE' if same else 'STRUCTURE DIFFERS'}: {rel(a)} vs {rel(b)}")
    return same


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="*", default=None)
    ap.add_argument("--name", default=None, help="output name stem (single --weights only)")
    ap.add_argument("--out-dir", default=None, help="default models/onnx (use models/onnx/test for trials)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two ONNX graphs' structure and exit")
    args = ap.parse_args()
    if args.compare:
        raise SystemExit(0 if compare(*args.compare) else 1)
    weights = args.weights or [ROOT / "weights" / f"yolo26{s}.pt" for s in "nsml"]
    for w in weights:
        export(w, args.name if (args.name and len(weights) == 1) else default_name(w), args.out_dir)


if __name__ == "__main__":
    main()
