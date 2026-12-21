"""Pipeline figure (figures/pipeline_final.{pdf,png}): the stages in order, what enters and
leaves each, and the points measured on the board (the rows of the results table).

  uv run --no-sync python scripts/laptop/make_pipeline_fig.py
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8})
FS = 8          # every text at 8 pt, the size of the IEEE caption: the figure is printed at 1:1 (\textwidth)

W, H = 7.16, 2.95
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

GREY, BLUE, ORANGE, GREEN = "#eeeeee", "#dbe8f6", "#fbe5cc", "#dcefd9"


def box(x, y, w, h, text, fc=GREY, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=fc, ec="#444444", lw=0.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS, fontweight="bold" if bold else "normal",
            linespacing=1.15)
    return (x, y, w, h)


def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.6, color="#333333",
                                 shrinkA=0, shrinkB=0))


# column 1: training and export
X1, W1 = 0.05, 1.17
b1 = box(X1, 1.93, W1, 0.62, "COCO weights\nyolo26{n,s,m,l}.pt\n(Ultralytics)")
b2 = box(X1, 1.04, W1, 0.62, "VisDrone, 30 epochs\nm, l: seeds 0 and 1\nn, s: seed 0")
b3 = box(X1, 0.15, W1, 0.62, "Export: FP32 ONNX\n$1\\times3\\times576\\times1024$\n$\\rightarrow 1\\times300\\times6$")
arrow((X1 + W1 / 2, 1.93), (X1 + W1 / 2, 1.66))
arrow((X1 + W1 / 2, 1.04), (X1 + W1 / 2, 0.77))

# column 2: the four branches (graphs)
X2, W2 = 1.50, 2.20
r_fp = box(X2, 2.15, W2, 0.40, "FP16 graph (no Q/DQ)", BLUE)
r_ptq = box(X2, 1.50, W2, 0.52, "PTQ: Q/DQ on every convolution,\nentropy calibration, 512 train images", ORANGE)
r_mix = box(X2, 0.84, W2, 0.54, "FP16: class branch, stride-8 branch,\nor class branch plus module 19", ORANGE)
r_qat = box(X2, 0.15, W2, 0.57, "QAT: 5 epochs in the class-FP16 graph\n(control: the same 5 epochs\nwithout quantizers)", GREEN)
for r in (r_fp, r_ptq):
    arrow((X1 + W1, 0.46), (X2, r[1] + r[3] / 2))
arrow((X2 + W2 / 2, 1.50), (X2 + W2 / 2, 1.38))

arrow((X2 + W2 / 2, 0.84), (X2 + W2 / 2, 0.72))

# column 3: TensorRT build on the board
X3, W3 = 4.00, 1.27
bb = box(X3, 0.55, W3, 1.55, "TensorRT 10.11\nbuild on\nJetson Orin Nano\n(15 W, 612 MHz)\n(FP16, or FP16 and\nINT8 for Q/DQ\ngraphs), layer check")
for r in (r_fp, r_ptq, r_mix, r_qat):
    arrow((X2 + W2, r[1] + r[3] / 2), (X3, min(max(r[1] + r[3] / 2, 0.65), 2.00)))

# column 4: measured rows
X4, W4 = 5.50, 1.62
rows = [(2.19, "B, M0, S, N  (FP16)", BLUE), (1.765, "B-Q, M1  (all convs INT8)", ORANGE),
        (1.34, "B-Q-C, M1-C, M1-S8, M1-C19", ORANGE), (0.915, "B-QAT and M1-QAT (final)", GREEN),
        (0.49, "B-FT, M0-FT  (controls)", BLUE)]
for y, t, c in rows:
    box(X4, y, W4, 0.34, t, c)
    arrow((X3 + W3, 1.32), (X4, y + 0.17))
ax.text(X4 + W4 / 2, 0.03, "accuracy (val, held-out test-dev),\nP50, P99 (ms), energy (mJ/frame)", ha="center",
        va="bottom", fontsize=FS, style="italic", linespacing=1.1)
for x, t in ((X1 + W1 / 2, "Training (cloud L4)"), (X2 + W2 / 2, "Graph preparation and fine-tuning"),
             (X3 + W3 / 2, "Board"), (X4 + W4 / 2, "Measured on the board")):
    ax.text(x, 2.66, t, ha="center", va="bottom", fontsize=FS, fontweight="bold")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out-dir", type=Path, default=ROOT / "figures")
out = parser.parse_args().out_dir
out.mkdir(exist_ok=True, parents=True)
for ext in ("pdf", "png"):
    fig.savefig(out / f"pipeline_final.{ext}", dpi=250)
print("wrote", out / "pipeline_final.{pdf,png}")
