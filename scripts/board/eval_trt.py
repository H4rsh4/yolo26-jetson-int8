"""Accuracy pass on the board: run an engine over the fixed evaluation set and
write COCO-format detections, which the laptop scores (scripts/laptop/score.py).
Not timed. Needs the 548 VisDrone val images in val_images/ (the board bundle unpacks them there).

  python3 scripts/board/eval_trt.py --engine engines/yolo26m_vd50s0_576x1024_fp16.engine --session M2S1

Writes results/board/predictions/<engine stem>.json (+ .meta.json).
Score threshold 0.001 and all 300 outputs per image, as for mAP.
"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

import tensorrt as trt
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import ROOT, load_rgb, decode, to_coco  # noqa: E402
from trt_common import EngineRunner, sha256  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--images", default=str(ROOT / "val_images"))
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--out", default=None)
    ap.add_argument("--session", default="", help="session id, recorded in the meta file")
    ap.add_argument("--board", default="", help="board hostname (default: the .board file)")
    ap.add_argument("--expect-images", type=int, default=548, help="abort if the folder holds another count")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        raise SystemExit(f"no images in {args.images}")
    if len(files) != args.expect_images:
        raise SystemExit(f"{len(files)} images in {args.images}, expected {args.expect_images} (bundle incomplete?)")
    runner = EngineRunner(args.engine)
    in_dtype = runner.inp.dtype            # float32 also for an explicit-quantization INT8 engine
    if in_dtype not in (torch.float32, torch.float16):
        raise SystemExit(f"engine input dtype {in_dtype} is not float32/float16")
    ep = Path(args.engine)
    build = json.loads(ep.with_suffix(".build.json").read_text()) if ep.with_suffix(".build.json").exists() else {}
    bf = ROOT / ".board"
    board = args.board or (bf.read_text().strip() if bf.exists() else "")
    out = Path(args.out) if args.out else ROOT / "results" / "board" / "predictions" / f"{Path(args.engine).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    dets, t0 = [], time.perf_counter()
    with torch.inference_mode():
        for i, f in enumerate(files):
            img = load_rgb(f).cuda()
            h0, w0 = img.shape[:2]
            r, top, left = runner.enqueue(img)
            runner.stream.synchronize()
            xyxy, score, cls = decode(runner.host_out[0].float(), r, top, left, h0, w0, args.conf)
            dets += to_coco(f.stem, xyxy, score, cls)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(files)} images", flush=True)
    out.write_text(json.dumps(dets))
    meta = {"engine": ep.name, "engine_sha256": sha256(args.engine), "session": args.session, "board": board,
            "container_hostname": socket.gethostname(),
            "precision": build.get("precision") or ep.stem.rsplit("_", 1)[-1], "onnx": build.get("onnx", ""),
            "input_dtype": str(in_dtype).replace("torch.", ""), "tensorrt": trt.__version__,
            "torch": torch.__version__, "n_images": len(files),
            "n_detections": len(dets), "conf": args.conf, "seconds": round(time.perf_counter() - t0, 1),
            "image_id": "file stem", "category_id": "class index + 1"}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}: {len(dets)} detections on {len(files)} images")


if __name__ == "__main__":
    main()
