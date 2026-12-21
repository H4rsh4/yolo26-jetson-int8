"""Predictions on VisDrone val with the project's fixed 1024 x 576 letterbox,
from a PyTorch checkpoint or an ONNX file, in the same COCO format as the
board's eval_trt.py. Score them with score.py.

  .venv\\Scripts\\python scripts\\laptop\\predict_val.py --weights runs\\train\\m_vd_e10_s0\\weights\\best.pt --name m_e10_s0_pt
  .venv\\Scripts\\python scripts\\laptop\\predict_val.py --onnx models\\onnx\\yolo26m_vd_576x1024.onnx --name m_vd_onnx

Use this, not Ultralytics' own val, for every reported accuracy: Ultralytics'
val letterboxes each batch to its own rectangle, so a 4:3 image would be seen
at 1024 x 768 instead of the engine's fixed 1024 x 576.
Writes results/laptop/predictions/<name>.json (--out-dir for trials elsewhere).
ONNX: --providers cpu|cuda|all (default all available: CUDA if ONNX Runtime has it, else CPU).
A Q/DQ (INT8) ONNX runs here through ONNX Runtime's own INT8 emulation/kernels: a check of
the graph, not a measurement of what TensorRT will do on the board.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, letterbox, load_rgb, decode, to_coco  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--weights")
    g.add_argument("--onnx")
    ap.add_argument("--name", required=True)
    ap.add_argument("--images", default=str(ROOT / "datasets" / "VisDrone" / "images" / "val"))
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "laptop" / "predictions"))
    ap.add_argument("--providers", choices=["all", "cpu", "cuda"], default="all", help="ONNX Runtime providers")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if args.weights:
        from ultralytics import YOLO
        net = YOLO(args.weights).model.float().eval().to(args.device)

        def run(x):
            with torch.inference_mode():
                return net(x.to(args.device))[0].float().cpu()
    else:
        import onnxruntime as ort
        avail = [p for p in ort.get_available_providers() if p in ("CUDAExecutionProvider", "CPUExecutionProvider")]
        providers = {"all": avail, "cpu": ["CPUExecutionProvider"],
                     "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"]}[args.providers]
        sess = ort.InferenceSession(args.onnx, providers=providers)
        iname = sess.get_inputs()[0].name

        def run(x):
            return torch.from_numpy(sess.run(None, {iname: x.numpy()})[0])

    dets, t0 = [], time.perf_counter()
    for i, f in enumerate(files):
        img = load_rgb(f)
        h0, w0 = img.shape[:2]
        x, (r, top, left) = letterbox(img)
        xyxy, s, c = decode(run(x)[0], r, top, left, h0, w0, args.conf)
        dets += to_coco(f.stem, xyxy, s, c)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)
    out = Path(args.out_dir) / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dets))
    meta = {"source": args.weights or args.onnx, "backend": "torch" if args.weights else "onnxruntime",
            "device": args.device if args.weights else "ort:" + ",".join(sess.get_providers()), "n_images": len(files), "n_detections": len(dets),
            "conf": args.conf, "seconds": round(time.perf_counter() - t0, 1)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}: {len(dets)} detections on {len(files)} images")


if __name__ == "__main__":
    main()
