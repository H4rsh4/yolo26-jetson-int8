"""Selection-subset numbers: laptop TensorRT engines on the 548-image test-dev selection subset
(data/testdev_sel548.txt), the set on which every choice (INT8 graph, QAT learning rate and length) was made.
Writes results/numbers/numbers_sel.tex with keys sel-<cfg>-{map,aps,map0,map1,spread} (mean over seeds 0 and 1) and
sel-rec-<x>-{qat,s0,s1} (share of the INT8 loss that QAT wins back against the equal-budget FP16 control).

  uv run --no-sync python scripts/laptop/sel_keys.py
"""
import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "models" / "onnx" / "test"
SRC = {   # cfg -> path pattern with {s} for the seed
    "m-fp16": "int8_sweep/yolo26m_vd30s{s}_576x1024/predictions/fp16",
    "m-int8cls": "int8_sweep/yolo26m_vd30s{s}_576x1024/predictions/extra_qdq-cls",
    "m-ft": "qat/laptop_trt/predictions/yolo26m_vd30s{s}ft_576x1024_fp16",
    "m-ftint8cls": "qat/laptop_trt/predictions/yolo26m_vd30s{s}ft_576x1024_qdq-cls_int8",
    "m-qat": "qat/laptop_trt/predictions/yolo26m_vd30s{s}qat_576x1024_qdq-cls_int8",
    "l-fp16": "int8_sweep/yolo26l_vd30s{s}_576x1024/predictions/fp16",
    "l-int8": "int8_sweep/yolo26l_vd30s{s}_576x1024/predictions/int8",
    "l-int8cls": "int8_sweep/yolo26l_vd30s{s}_576x1024/predictions/extra_qdq-cls",
    "l-int8c19": "int8_sweep/yolo26l_vd30s{s}_576x1024_cls19/predictions/extra_qdq-c19",
    "l-ft": "qat/laptop_trt/predictions/yolo26l_vd30s{s}ft_576x1024_fp16",
    "l-ftint8cls": "qat/laptop_trt/predictions/yolo26l_vd30s{s}ft_576x1024_qdq-cls_int8",
    "l-qat": "qat/laptop_trt/predictions/yolo26l_vd30s{s}qat_576x1024_qdq-cls_int8",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results/numbers/numbers_sel.tex")
    out = parser.parse_args().out
    nums, m = {}, {}
    for cfg, pat in SRC.items():
        vals = {}
        for s in (0, 1):
            p = T / (pat.format(s=s) + ".metrics.json")
            if p.exists():
                mt = json.loads(p.read_text())
                if mt.get("n_images") == 548:
                    vals[s] = mt
        if not vals:
            print(f"missing: {cfg}")
            continue
        m[cfg] = vals
        nums[f"sel-{cfg}-map"] = f"{statistics.mean(v['map50_95'] for v in vals.values()):.1f}"
        nums[f"sel-{cfg}-aps"] = f"{statistics.mean(v['ap_small'] for v in vals.values()):.1f}"
        for s, v in vals.items():
            nums[f"sel-{cfg}-map{s}"] = f"{v['map50_95']:.2f}"
        if len(vals) == 2:
            nums[f"sel-{cfg}-spread"] = f"{abs(vals[0]['map50_95'] - vals[1]['map50_95']):.1f}"
    for x in "lm":
        ptq = f"{x}-int8cls"
        if all(c in m for c in (f"{x}-qat", f"{x}-ft", ptq)):
            recs = {}
            for s in (0, 1):
                if all(s in m[c] for c in (f"{x}-qat", f"{x}-ft", ptq)):
                    q, f, p = (m[c][s]["map50_95"] for c in (f"{x}-qat", f"{x}-ft", ptq))
                    recs[s] = 100 * (q - p) / (f - p)
                    nums[f"sel-rec-{x}-s{s}"] = f"{recs[s]:.0f}"
            if recs:
                nums[f"sel-rec-{x}-qat"] = f"{statistics.mean(recs.values()):.0f}"
    for a, b in (("l-qat", "m-ft"), ("l-qat", "m-fp16"), ("l-fp16", "m-fp16"), ("l-ft", "m-ft"), ("l-qat", "l-fp16")):
        if f"sel-{a}-map" in nums and f"sel-{b}-map" in nums:
            d = statistics.mean(v["map50_95"] for v in m[a].values()) - statistics.mean(v["map50_95"] for v in m[b].values())
            nums[f"sel-d-{a}-{b}"] = f"{d:.1f}".replace("-0.0", "0.0")
    minus = lambda v: re.sub(r"^-(?=\d)", r"\\ensuremath{-}", v)  # noqa: E731
    if not m:
        raise SystemExit("No selection scores found")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(("\n".join(
        f"\\expandafter\\def\\csname num@{k}\\endcsname{{{minus(v)}}}" for k, v in sorted(nums.items())) + "\n").encode())
    for k, v in sorted(nums.items()):
        print(k, v)
    print(f"wrote {out} ({len(nums)} keys)")


if __name__ == "__main__":
    main()
