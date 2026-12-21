"""Sanity check before the board: the exported ONNX file (onnxruntime, CPU)
must give the same detections as the PyTorch checkpoint on the same
letterboxed frame, and the boxes must land on objects.

  .venv\\Scripts\\python scripts\\laptop\\check_onnx.py --onnx models\\onnx\\yolo26m_576x1024.onnx --weights weights\\yolo26m.pt

Prints the largest difference over confident detections and draws both sets
of boxes into figures/onnx_check_<onnx stem>.jpg (--fig to put it elsewhere,
--fig none for no drawing). Exit code 1 if the two disagree: a different number
of confident detections, a box off by more than --box-tol px, a score off by
more than --score-tol, or a different class. prepare_onnx.py calls check().
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, letterbox, load_rgb, decode  # noqa: E402


def check(onnx_path, weights, image=None, conf=0.25, fig="default", box_tol=0.5, score_tol=0.005):
    """Run both on one frame; return a dict with the comparison and ok=True/False."""
    import onnxruntime as ort
    from ultralytics import YOLO

    image = image or str(ROOT / "data" / "frame_1920x1080.png")
    img = load_rgb(image)
    x, (r, top, left) = letterbox(img)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    y_ort = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    yolo = YOLO(str(weights))
    net = yolo.model.float().eval()
    with torch.inference_mode():
        y_pt = net(x)[0].numpy()
    print(f"onnx output {y_ort.shape}, torch output {y_pt.shape}")

    def confident(y):
        y = y[0][y[0][:, 4] >= conf]
        return y[np.argsort(-y[:, 4])]
    a, b = confident(y_ort), confident(y_pt)
    n = min(len(a), len(b))
    res = {"onnx": str(onnx_path), "weights": str(weights), "image": str(image), "conf": conf,
           "n_onnx": int(len(a)), "n_torch": int(len(b)), "box_diff_px": None, "score_diff": None,
           "classes_equal": None}
    print(f"confident detections: onnx {len(a)}, torch {len(b)}")
    if n:
        res["box_diff_px"] = float(np.abs(a[:n, :4] - b[:n, :4]).max())
        res["score_diff"] = float(np.abs(a[:n, 4] - b[:n, 4]).max())
        res["classes_equal"] = bool((a[:n, 5] == b[:n, 5]).all())
        print(f"max |diff| over the top {n}: boxes {res['box_diff_px']:.3f} px, "
              f"scores {res['score_diff']:.4f}, classes equal {res['classes_equal']}")
    res["ok"] = bool(len(a) == len(b) and (n == 0 or (res["box_diff_px"] <= box_tol and
                                                       res["score_diff"] <= score_tol and res["classes_equal"])))

    if fig != "none":
        from PIL import Image, ImageDraw
        h0, w0 = img.shape[:2]
        im = Image.fromarray(img.numpy())
        d = ImageDraw.Draw(im)
        names = yolo.names
        for y, color in ((y_pt, (0, 255, 0)), (y_ort, (255, 0, 255))):
            xyxy, s, c = decode(torch.from_numpy(y[0]), r, top, left, h0, w0, conf)
            for (x1, y1, x2, y2), si, ci in zip(xyxy.tolist(), s.tolist(), c.tolist()):
                d.rectangle([x1, y1, x2, y2], outline=color, width=2)
                d.text((x1, max(0, y1 - 10)), f"{names[int(ci)]} {si:.2f}", fill=color)
        out = ROOT / "figures" / f"onnx_check_{Path(onnx_path).stem}.jpg" if fig == "default" else Path(fig)
        out.parent.mkdir(parents=True, exist_ok=True)
        im.save(out, quality=90)
        res["figure"] = str(out)
        print(f"drew boxes (green torch, magenta onnx) into {out}")
    print("CHECK OK" if res["ok"] else "CHECK FAILED: ONNX and PyTorch disagree")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", default=str(ROOT / "data" / "frame_1920x1080.png"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--fig", default="default", help="figure path, 'default' (figures/onnx_check_<stem>.jpg) or 'none'")
    ap.add_argument("--box-tol", type=float, default=0.5)
    ap.add_argument("--score-tol", type=float, default=0.005)
    args = ap.parse_args()
    res = check(args.onnx, args.weights, args.image, args.conf, args.fig, args.box_tol, args.score_tol)
    raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
