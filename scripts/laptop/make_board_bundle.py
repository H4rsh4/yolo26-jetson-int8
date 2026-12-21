"""Pack everything the Jetson needs for the board work into ONE tar.gz
(the board has tar; no zip/unzip needed), plus a SHA256SUMS file inside it that a
board-side step checks after unpacking.

  uv run --no-sync python scripts/laptop/make_board_bundle.py --final --list  # 26 VisDrone exports and COCO canary
  uv run --no-sync python scripts/laptop/make_board_bundle.py --out board_bundle.tar.gz --max-onnx-mb 400
  uv run --no-sync python scripts/laptop/make_board_bundle.py --onnx-glob "yolo26[lm]_vd50s*_576x1024*.onnx"

Contents (paths are relative to the project root on the board, ~/project):
  scripts/common.py, scripts/board/*          (no __pycache__)
  data/frame_1920x1080.png                    the replayed camera frame
  val_images/*.jpg                            all VisDrone val images (default folder of eval_trt.py)
  testdev_holdout/*.jpg                       only with --testdev-holdout: the 1,062 test-dev images outside
                                              the selection subset (eval_testdev.sh)
  models/onnx/<contract-named VisDrone ONNX>  floating point  yolo26<x>_vd<ep>s<seed>_576x1024.onnx
                                              Q/DQ INT8       <stem>_qdq.onnx, <stem>_qdq-{s8,cls,cs8,head,c19}.onnx
                                              (+ their small <stem>_qdq*.json descriptors)
  SHA256SUMS                                  one line per file above, verified with `sha256sum -c`

Never included: jetson/ (private key), models/onnx/test/, models/onnx/manifest.json, any weights (*.pt), training images or selection images.
--final includes the COCO canary and held-out images and rejects incomplete exports.
"""
import argparse
import fnmatch
import hashlib
import io
import re
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# yolo26l_vd30s0_576x1024.onnx, ..._qdq.onnx, ..._qdq-s8.onnx, ..._qdq-cls.onnx
ONNX_RE = re.compile(r"^yolo26[nslm]_vd\d+s\d+(_qat|_ft)?_576x1024(_qdq(-s8|-cls|-cs8|-head|-c19)?)?\.onnx$")
IMG_EXT = {".jpg", ".jpeg", ".png"}
EXPECTED_VAL = 548
EXPECTED_HOLDOUT = 1062            # VisDrone test-dev (1,610) minus the 548-image selection subset
FORBIDDEN_PARTS = {"jetson", "test", "__pycache__", ".git"}
FORBIDDEN_SUFFIX = {".pt", ".pth", ".conf", ".pem", ".key", ".engine"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def final_exports():
    """The 26 evaluated graph/seed combinations plus the untrained-on-VisDrone canary."""
    yield "yolo26m_576x1024.onnx"
    for size in "ns":
        yield f"yolo26{size}_vd30s0_576x1024.onnx"
    for size in "ml":
        for seed in (0, 1):
            stem = f"yolo26{size}_vd30s{seed}"
            suffixes = ["", "_qdq", "_qdq-cls"]
            if size == "l":
                suffixes.extend(["_qdq-s8", "_qdq-c19"])
            for suffix in suffixes:
                yield f"{stem}_576x1024{suffix}.onnx"
            yield f"{stem}_ft_576x1024.onnx"
            yield f"{stem}_qat_576x1024_qdq-cls.onnx"


def collect(args):
    """-> list of (arcname, Path), plus notes (strings to print)."""
    items, notes = [], []

    items.append(("scripts/common.py", ROOT / "scripts" / "common.py"))
    for p in sorted((ROOT / "scripts" / "board").iterdir()):
        if p.is_file() and p.suffix not in (".pyc",):
            items.append((f"scripts/board/{p.name}", p))
    items.append(("data/frame_1920x1080.png", ROOT / "data" / "frame_1920x1080.png"))

    val = ROOT / "datasets" / "VisDrone" / "images" / "val"
    if args.no_images:
        notes.append("val images skipped (--no-images)")
    else:
        imgs = sorted(p for p in val.iterdir() if p.suffix.lower() in IMG_EXT)
        if len(imgs) != EXPECTED_VAL:
            raise SystemExit(f"{val} has {len(imgs)} images, expected {EXPECTED_VAL}")
        items += [(f"val_images/{p.name}", p) for p in imgs]

    if args.testdev_holdout:
        test = ROOT / "datasets" / "VisDrone" / "images" / "test"
        sel = {p.name for p in (ROOT / "datasets" / "VisDrone" / "images" / "testdev_sel548").iterdir()}
        if args.final:
            expected = {Path(line).name for line in (ROOT / "data/testdev_sel548.txt").read_text().splitlines() if line}
            if sel != expected:
                raise SystemExit("testdev_sel548 does not match the selection manifest")
        hold = sorted(p for p in test.iterdir() if p.suffix.lower() in IMG_EXT and p.name not in sel)
        if len(sel) != EXPECTED_VAL or len(hold) != EXPECTED_HOLDOUT:
            raise SystemExit(f"test-dev: {len(sel)} selection and {len(hold)} held-out images, "
                             f"expected {EXPECTED_VAL} and {EXPECTED_HOLDOUT}")
        items += [(f"testdev_holdout/{p.name}", p) for p in hold]

    onnx_dir = ROOT / "models" / "onnx"
    cands = sorted(p for p in onnx_dir.glob("*.onnx") if p.is_file())
    if args.final:
        picked = sorted(onnx_dir / name for name in final_exports())
        missing = [p.name for p in picked if not p.is_file()]
        if missing:
            raise SystemExit("missing final exports: " + ", ".join(missing))
    elif args.onnx_glob:
        picked = [p for p in cands if any(fnmatch.fnmatch(p.name, g) for g in args.onnx_glob)]
        bad = [p.name for p in picked if not ONNX_RE.match(p.name)]
        if bad:
            raise SystemExit(f"--onnx-glob matched files that are not contract-named VisDrone ONNX: {bad}")
    else:
        picked = [p for p in cands if ONNX_RE.match(p.name)]
    skipped = [p.name for p in cands if p not in picked]
    if args.max_onnx_mb:
        big = [p for p in picked if p.stat().st_size > args.max_onnx_mb * 2**20]
        picked = [p for p in picked if p not in big]
        skipped += [f"{p.name} (> {args.max_onnx_mb} MB)" for p in big]
    if skipped:
        notes.append("ONNX files NOT packed: " + ", ".join(skipped))
    if not picked:
        notes.append("NOTE: no VisDrone ONNX files (yolo26<x>_vd<ep>s<seed>_576x1024[_qdq|_qdq-s8|_qdq-cls].onnx) in "
                     "models/onnx/ yet; packing scripts, frame and val images only. Rebuild the bundle when "
                     "the ONNX files exist.")
    for p in picked:
        items.append((f"models/onnx/{p.name}", p))
        meta = p.with_suffix(".json")
        if "_qdq" in p.name and meta.exists():
            items.append((f"models/onnx/{meta.name}", meta))

    for arc, p in items:
        parts = set(Path(arc).parts)
        if parts & FORBIDDEN_PARTS or Path(arc).suffix in FORBIDDEN_SUFFIX or not p.exists():
            raise SystemExit(f"refusing to pack {arc} ({p})")
        if p.suffix in (".sh", ".py") and b"\r\n" in p.read_bytes():
            raise SystemExit(f"{arc} has Windows line endings (CRLF); bash on the board would fail on it")
    return items, notes, picked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "board_bundle.tar.gz"))
    ap.add_argument("--onnx-glob", action="append",
                    help="select ONNX files by glob (repeatable); default: every contract-named VisDrone ONNX")
    ap.add_argument("--max-onnx-mb", type=float, default=0, help="leave out ONNX files larger than this")
    ap.add_argument("--no-images", action="store_true", help="skip the val images (quick tests only)")
    ap.add_argument("--testdev-holdout", action="store_true",
                    help="add the 1,062 held-out test-dev images (not in testdev_sel548) as testdev_holdout/")
    ap.add_argument("--list", action="store_true", help="print what would be packed and exit")
    ap.add_argument("--final", action="store_true", help="select the final 27 graphs and both evaluation sets")
    args = ap.parse_args()
    if args.final:
        if args.no_images or args.max_onnx_mb or args.onnx_glob:
            ap.error("--final requires all inputs and cannot be combined with filters")
        args.testdev_holdout = True

    items, notes, picked = collect(args)
    for n in notes:
        print(n)
    if args.list:
        for arc, p in items:
            print(f"  {p.stat().st_size / 2**20:8.2f} MB  {arc}")
        return

    sums = []
    for arc, p in items:
        sums.append(f"{sha256_file(p)}  {arc}")
    sums_bytes = ("\n".join(sums) + "\n").encode()

    out = Path(args.out)
    tmp = out.with_suffix(out.suffix + ".part")

    def norm(ti, mode):
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        ti.mode = mode
        return ti

    with tarfile.open(tmp, "w:gz", compresslevel=6, format=tarfile.GNU_FORMAT) as tar:
        ti = tarfile.TarInfo("SHA256SUMS")
        ti.size = len(sums_bytes)
        ti.mtime = int(max(p.stat().st_mtime for _, p in items))
        tar.addfile(norm(ti, 0o644), io.BytesIO(sums_bytes))
        for arc, p in items:
            ti = tar.gettarinfo(str(p), arcname=arc)
            tar.addfile(norm(ti, 0o755 if p.suffix in (".sh", ".py") else 0o644), open(p, "rb"))
    tmp.replace(out)

    n_img = sum(a.startswith("val_images/") for a, _ in items)
    n_hold = sum(a.startswith("testdev_holdout/") for a, _ in items)
    n_onnx = sum(a.endswith(".onnx") for a, _ in items)
    print(f"files: {len(items)} ({n_img} val images, {n_hold} held-out test-dev images, {n_onnx} ONNX, "
          f"{sum(a.startswith('scripts/') for a, _ in items)} script files)")
    print(f"wrote {out}  {out.stat().st_size / 2**20:.1f} MiB  sha256 {sha256_file(out)}")
    print("on the board:  tar xzf board_bundle.tar.gz -C ~/project && cd ~/project && sha256sum -c --quiet SHA256SUMS "
          "&& echo BUNDLE OK")


if __name__ == "__main__":
    sys.exit(main())
