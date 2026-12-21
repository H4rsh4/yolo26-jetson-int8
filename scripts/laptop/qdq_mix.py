"""Mix two calibrations of the same Q/DQ graph: copy the activation scales of selected nodes' inputs from a donor
(e.g. max calibration) into a base (e.g. entropy calibration). Weights and every other scale stay the base's.
Both files must come from the same floating-point ONNX with the same quantize_onnx.py settings, so that their
activation Q nodes quantize the same tensors.

  uv run --no-sync python scripts/laptop/qdq_mix.py --base models/onnx/yolo26l_vd5s0_576x1024_qdq.onnx \
      --donor models/onnx/test/calib_max/yolo26l_vd5s0_576x1024_qdq.onnx --nodes "/model\\.23/one2one_cv3\\." \
      --out models/onnx/test/calib_mix/yolo26l_vd5s0_576x1024_qdq-mixcls.onnx

A Q node's scale changes when any consumer of its DQ output is a selected node (a tensor shared with unselected
nodes, such as the input of the whole head, takes the donor's scale for all of them). Writes <out>.json with the
tensors whose scale changed, their base and donor amax.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--nodes", required=True, help="regex on node names: the inputs of these nodes take donor scales")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base, donor = onnx.load(args.base), onnx.load(args.donor)
    rx = re.compile(args.nodes)

    def index(m):
        init = {t.name: t for t in m.graph.initializer}
        cons = {}
        for n in m.graph.node:
            for i in n.input:
                cons.setdefault(i, []).append(n)
        q_by_tensor = {n.input[0]: n for n in m.graph.node
                       if n.op_type == "QuantizeLinear" and n.input[0] not in init}
        return init, cons, q_by_tensor

    b_init, b_cons, b_q = index(base)
    d_init, _, d_q = index(donor)
    changed = []
    for tensor, q in b_q.items():
        dqs = [c for c in b_cons.get(q.output[0], []) if c.op_type == "DequantizeLinear"]
        users = [u for dq in dqs for u in b_cons.get(dq.output[0], [])]
        if not any(rx.search(u.name) for u in users):
            continue
        if tensor not in d_q:
            raise SystemExit(f"donor has no activation Q node for {tensor}: not the same Q/DQ graph")
        b_s, d_s = b_init[q.input[1]], d_init[d_q[tensor].input[1]]
        old, new = numpy_helper.to_array(b_s), numpy_helper.to_array(d_s)
        if old.shape != new.shape:
            raise SystemExit(f"{tensor}: scale shapes differ {old.shape} vs {new.shape}")
        b_s.CopyFrom(numpy_helper.from_array(new.astype(old.dtype), b_s.name))
        changed.append({"tensor": tensor, "base_amax": float(np.max(old)) * 127, "donor_amax": float(np.max(new)) * 127,
                        "users": sorted({u.name for u in users})})
    if not changed:
        raise SystemExit(f"no activation Q node feeds a node matching {args.nodes}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(base, str(out))
    out.with_suffix(".json").write_text(json.dumps({"base": args.base, "donor": args.donor, "nodes": args.nodes,
                                                    "changed": changed}, indent=1))
    for c in changed:
        print(f"  {c['base_amax']:8.3f} -> {c['donor_amax']:8.3f}  {c['tensor']}")
    print(f"wrote {out}: {len(changed)} activation scales from the donor")


if __name__ == "__main__":
    main()
