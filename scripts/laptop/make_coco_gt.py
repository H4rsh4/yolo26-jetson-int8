"""COCO-format ground truth for VisDrone2019-DET val, built from the same
YOLO-format labels that Ultralytics trains and validates on (its conversion
drops ignored regions and the "others" class). Needed by score.py.

  .venv\\Scripts\\python scripts\\laptop\\make_coco_gt.py
Writes data/visdrone_val_coco.json. For the INT8 selection set (a fixed 548-image subset of test-dev):
  .venv\\Scripts\\python scripts\\laptop\\make_coco_gt.py --images datasets\\VisDrone\\images\\testdev_sel548 --labels datasets\\VisDrone\\labels\\test --out data\\visdrone_testdev_sel548_coco.json
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, NAMES  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png")


def yolo_boxes(label_file, w, h):
    """YOLO label lines -> (cls, x, y, bw, bh) in pixels."""
    out = []
    if label_file.exists():
        for line in label_file.read_text().split("\n"):
            p = line.split()
            if len(p) < 5:
                continue
            c, xc, yc, bw, bh = int(p[0]), *map(float, p[1:5])
            out.append((c, (xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "datasets" / "VisDrone" / "images" / "val"))
    ap.add_argument("--labels", default=None, help="default: images path with images -> labels")
    ap.add_argument("--out", default=str(ROOT / "data" / "visdrone_val_coco.json"))
    args = ap.parse_args()
    img_dir = Path(args.images)
    lab_dir = Path(args.labels) if args.labels else Path(str(img_dir).replace("images", "labels"))
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"no images in {img_dir}")

    images, anns = [], []
    for i, f in enumerate(files, 1):
        with Image.open(f) as im:
            w, h = im.size
        images.append({"id": i, "file_name": f.name, "width": w, "height": h})
        for c, x, y, bw, bh in yolo_boxes(lab_dir / f"{f.stem}.txt", w, h):
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c + 1,
                         "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                         "area": round(bw * bh, 2), "iscrowd": 0})
    gt = {"info": {"description": f"VisDrone2019-DET {img_dir.name}, from Ultralytics YOLO labels"},
          "images": images, "annotations": anns,
          "categories": [{"id": k + 1, "name": n} for k, n in enumerate(NAMES)]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(gt))
    print(f"wrote {args.out}: {len(images)} images, {len(anns)} boxes")


if __name__ == "__main__":
    main()
