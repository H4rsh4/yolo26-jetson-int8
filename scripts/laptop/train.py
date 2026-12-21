"""Fine-tune a COCO-pretrained YOLO26 on VisDrone2019-DET train at 1024.
Reported runs use Colab A100 at batch 8, through scripts/colab/run_colab.sh. The
laptop GPU (RTX 4060, 8 GB) needs batch 4; run it from the project root.

  .venv\\Scripts\\python scripts\\laptop\\train.py --size m --epochs 10 --seed 0

Identical settings for every size: imgsz 1024, Ultralytics accumulates
gradients to a nominal batch of 64 (so batch 4 or 8 gives the same effective
batch), AMP, same seed, Ultralytics' default augmentation.
Optimizer: optimizer=auto picks AdamW, lr0 = 0.002*5/(4+10) = 0.000714,
momentum 0.9, while ceil(6471/64) * epochs <= 10,000, i.e. up to 98 epochs,
and MuSGD (lr0 0.01) above that. Every planned run (5, 20, 50 epochs) gets
AdamW; pin the optimizer before training longer than 98 epochs.
Run name: <size>_vd_e<epochs>_s<seed>, under runs/train/.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=list("nsml"), required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--close-mosaic", type=int, default=None, help="default: min(10, epochs // 4)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default=None)
    ap.add_argument("--stop-after", type=int, default=0,
                    help="stop after this many epochs, keeping the --epochs schedule (LR, warm-up, mosaic) unchanged")
    ap.add_argument("--resume", action="store_true",
                    help="resume <project>/<name>/weights/last.pt; only --batch/--workers may change")
    ap.add_argument("--project", default=str(ROOT / "runs" / "train"),
                    help="folder that holds the run folder (Colab: a Google Drive folder, so runs survive a disconnect)")
    args = ap.parse_args()

    import os
    os.chdir(ROOT)  # Ultralytics resolves helper weights (AMP check) relative to the cwd
    from ultralytics import YOLO
    name = args.name or f"{args.size}_vd_e{args.epochs}_s{args.seed}"
    if args.resume:
        YOLO(str(Path(args.project) / name / "weights" / "last.pt")).train(
            resume=True, batch=args.batch, workers=args.workers)
        return
    model = YOLO(str(ROOT / "weights" / f"yolo26{args.size}.pt"))
    if args.stop_after:
        def stop(trainer):  # runs after the epoch's validation and checkpoint save
            if trainer.epoch + 1 >= args.stop_after:
                trainer.stop = True
        model.add_callback("on_fit_epoch_end", stop)
    model.train(
        data=str(ROOT / "data" / "VisDrone.yaml"), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        seed=args.seed, deterministic=True, workers=args.workers, device=args.device, amp=True, cache=False,
        close_mosaic=args.close_mosaic if args.close_mosaic is not None else min(10, args.epochs // 4),
        project=args.project, name=name, exist_ok=False, plots=True, val=True,
    )
    print(f"\nlast weights: {Path(args.project) / name / 'weights' / 'last.pt'}")
    print("next: scripts\\laptop\\predict_val.py --weights <that file> --name " + name + "_pt, then score.py")


if __name__ == "__main__":
    main()
