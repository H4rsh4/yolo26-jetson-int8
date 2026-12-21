"""Detection-error diagnostic chart (figures/duplicate_detections.{pdf,png}) from results/final_diagnostics.csv.

Shows the matched and duplicate box counts (548 VisDrone validation images, rebuilt 612 MHz TensorRT engines,
score >= 0.25, IoU >= 0.5, mean of training seeds 0 and 1): post-training INT8 across all convolutions (M1)
causes a ~20x surge in duplicate boxes on YOLO26's NMS-free one-to-one head; keeping the 15 class-branch
convolutions in FP16 (M1-C) suppresses the duplicates, and QAT (M1-QAT) recovers true matches beyond FP16 M0.

  uv run --no-sync python scripts/laptop/make_diagnostics_fig.py
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "font.size": 8.5,
})

ORDER = [
    ("M0", "M0 · yolo26l FP16"),
    ("M1", "M1 · yolo26l INT8 (all convs)"),
    ("M1-S8", "M1-S8 · INT8, stride-8 FP16"),
    ("M1-C", "M1-C · INT8, class FP16"),
    ("M1-C19", "M1-C19 · INT8, class + mod. 19 FP16"),
    ("M1-QAT", "M1-QAT · QAT INT8, class FP16"),
]


def load_means(csv_path: Path):
    by_row = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_row[r["row"]].append({k: int(r[k]) for k in ("matched", "duplicate", "wrong_class", "unmatched")})
    out = {}
    for key, _ in ORDER:
        seeds = by_row[key]
        out[key] = {
            k: sum(s[k] for s in seeds) / len(seeds)
            for k in ("matched", "duplicate", "wrong_class", "unmatched")
        }
        out[key]["dup_seeds"] = [s["duplicate"] for s in seeds]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=ROOT / "results" / "final_diagnostics.csv")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args = ap.parse_args()

    data = load_means(args.csv)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.4, 2.85), sharey=True,
                                     gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.08})

    ys = list(range(len(ORDER) - 1, -1, -1))
    labels = [lbl for _, lbl in ORDER]
    bar_h = 0.58

    for y, (key, _) in zip(ys, ORDER):
        d = data[key]
        is_qat = key == "M1-QAT"
        c_match = "#2b7a3d" if is_qat else "#e86e25"
        ax_l.barh(y, d["matched"], height=bar_h, color=c_match, edgecolor="#333333", linewidth=0.5)
        ax_l.text(d["matched"] + 350, y, f"{d['matched']:,.0f}", va="center", ha="left",
                  fontsize=8, fontweight="bold" if is_qat else "normal", color="#1f1f1f")

        dup, wc, unm = d["duplicate"], d["wrong_class"], d["unmatched"]
        ax_r.barh(y, dup, height=bar_h, color="#d93b3b", edgecolor="#333333", linewidth=0.5,
                  label="Duplicate (same object & class)" if y == ys[0] else None)
        ax_r.barh(y, wc, left=dup, height=bar_h, color="#9aa0a6", edgecolor="#333333", linewidth=0.5,
                  label="Wrong class" if y == ys[0] else None)
        ax_r.barh(y, unm, left=dup + wc, height=bar_h, color="#dadce0", edgecolor="#333333", linewidth=0.5,
                  label="Unmatched / background" if y == ys[0] else None)

        tot_false = dup + wc + unm
        if dup >= 4000:
            s0, s1 = d["dup_seeds"]
            ax_r.text(dup / 2, y, f"Seeds: {s0:,} / {s1:,}", va="center", ha="center",
                      fontsize=7.6, fontweight="bold", color="white")
        ax_r.text(tot_false + 400, y, f"{dup:,.0f} dup ({tot_false:,.0f} total)", va="center", ha="left",
                  fontsize=7.8, fontweight="bold" if key in ("M1", "M1-QAT") else "normal", color="#1f1f1f")

    ax_l.set_yticks(ys)
    ax_l.set_yticklabels(labels, fontsize=8.3)
    for tick, (key, _) in zip(ax_l.get_yticklabels(), ORDER):
        if key == "M1-QAT":
            tick.set_fontweight("bold")

    ax_l.set_xlim(0, 32000)
    ax_r.set_xlim(0, 39500)
    ax_l.set_xlabel("True matched boxes (548 val images, mean of 2 seeds)")
    ax_r.set_xlabel("False boxes by category (conf ≥ 0.25, IoU ≥ 0.5)")
    ax_l.set_title("Matched Detections (Higher = Better)", fontsize=9, fontweight="bold", pad=6)
    ax_r.set_title("False Detections: INT8 Class-Branch Duplicate Surge", fontsize=9, fontweight="bold", pad=6)

    for ax in (ax_l, ax_r):
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v/1000)}k" if v else "0"))

    ax_r.legend(loc="upper center", bbox_to_anchor=(-0.03, 1.24), ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.29, right=0.98, top=0.82, bottom=0.17)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"duplicate_detections.{ext}", dpi=250)
    print("wrote", args.out_dir / "duplicate_detections.{pdf,png}")


if __name__ == "__main__":
    main()
