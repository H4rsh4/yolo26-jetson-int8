"""Download VisDrone2019-DET and the COCO-pretrained YOLO26 weights into the
project (never Ultralytics' global datasets_dir), and make the replayed
1920 x 1080 frame used for timing on the board.

  .venv\\Scripts\\python scripts\\laptop\\download_data.py

Creates:
  data/VisDrone.yaml              Ultralytics' VisDrone.yaml with path = datasets/VisDrone (absolute)
  datasets/VisDrone/              images/{train,val,test}, labels/{train,val,test} (about 2.3 GB)
  weights/yolo26{n,s,m,l}.pt      COCO-pretrained, Ultralytics 8.4.14 assets
  data/frame_1920x1080.png        one val image at camera resolution (timing input)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, CAM_W, CAM_H  # noqa: E402

import ultralytics  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402
from ultralytics.utils.downloads import attempt_download_asset  # noqa: E402

SIZES = ["n", "s", "m", "l"]


def write_yaml():
    src = Path(ultralytics.__file__).parent / "cfg" / "datasets" / "VisDrone.yaml"
    dst = ROOT / "data" / "VisDrone.yaml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    root = (ROOT / "datasets" / "VisDrone").as_posix()
    lines = src.read_text(encoding="utf-8").splitlines()
    out = [f"path: {root} # project-local dataset root" if ln.startswith("path:") else ln for ln in lines]
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dst


def make_frame(val_dir):
    from PIL import Image
    files = sorted(Path(val_dir).glob("*.jpg"))
    # prefer a 16:9 image so no padding/stretching is involved
    pick = next((f for f in files if abs(Image.open(f).size[0] / Image.open(f).size[1] - 16 / 9) < 0.01), files[0])
    with Image.open(pick) as im:
        im = im.convert("RGB")
        if im.size != (CAM_W, CAM_H):
            im = im.resize((CAM_W, CAM_H), Image.BILINEAR)
        out = ROOT / "data" / "frame_1920x1080.png"
        im.save(out)
    (ROOT / "data" / "frame_1920x1080.source.txt").write_text(f"{pick.name}\n")
    print(f"frame: {out} from {pick.name}")


def main():
    y = write_yaml()
    print(f"dataset config: {y}")
    info = check_det_dataset(str(y), autodownload=True)
    print(f"dataset ready: train={info['train']} val={info['val']}")
    (ROOT / "weights").mkdir(exist_ok=True)
    for s in SIZES:
        p = attempt_download_asset(ROOT / "weights" / f"yolo26{s}.pt")
        print(f"weights: {p}")
    make_frame(info["val"])


if __name__ == "__main__":
    main()
