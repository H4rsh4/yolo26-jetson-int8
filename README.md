# YOLO26 INT8 on Jetson Orin Nano

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)
![TensorRT 10.11](https://img.shields.io/badge/TensorRT-10.11-76b900?logo=nvidia&logoColor=white)
![Jetson Orin Nano, 15 W](https://img.shields.io/badge/Jetson%20Orin%20Nano-15%20W-76b900?logo=nvidia&logoColor=white)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white)

**A quantized yolo26l that beats FP16 yolo26m on a 15 W Jetson Orin Nano: higher mAP on two test splits,
8% lower P99 latency and 24% less energy per frame.**

With the entropy calibration used here (4,096 histogram bins), quantizing every convolution of yolo26l to INT8 costs
7.8 points of mAP50-95 and multiplies duplicate boxes by 20, and the NMS-free head has no later step that removes
them. [Other calibrators lose less](#how-much-of-the-loss-comes-from-the-calibrator). This project keeps the 15
class-branch convolutions in FP16, fine-tunes for five epochs with fake quantizers at exactly the places TensorRT
quantizes, and measures the result on the board: the whole per-frame path, three timing sessions, two training seeds,
a held-out split and paired bootstrap intervals.

<p align="center">
  <img src="figures/tradeoff_final_p99.png" width="600" alt="Validation mAP50-95 against whole-path P99 latency for 14 YOLO26 configurations on a Jetson Orin Nano at 612 MHz">
</p>
<p align="center"><sub>Validation mAP50-95 against whole-path P99 latency at 612 MHz. The dashed line is the 30 FPS
budget (33.3 ms). B is yolo26m FP16, M0 is yolo26l FP16, and the stars are the INT8 + QAT models from this repo:
M1-QAT (yolo26l) and B-QAT (yolo26m). <a href="#configuration-names">All names</a>.</sub></p>

<p align="center"><b><a href="results/final_table.md">All results</a> · <a href="REPRODUCE.md">Reproduce</a> ·
<a href="#limitations">Limitations</a></b></p>

## Results

Jetson Orin Nano in 15 W mode (GPU at 612 MHz), TensorRT 10.11, batch 1. Each 1920×1080 frame is letterboxed to
1024×576 on the GPU. Latency covers the whole per-frame path. P99 and energy are medians of three sessions of 1,000
frames, with idle power subtracted. INT8 activation ranges come from entropy calibration with 4,096 histogram bins on
512 training images. Accuracy is the mean of two training seeds, scored from the board's engine outputs on 548 val and
1,062 held-out test-dev images of
[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) (10 classes of people and vehicles; 68.6% of
objects are smaller than 32×32 px).

| Model | Precision | Val mAP50-95 (%) | Held-out mAP50-95 (%) | P99 (ms) | Energy (mJ/frame) | Meets 30 FPS |
|:--|:--|--:|--:|--:|--:|:-:|
| yolo26m (baseline) | FP16 | 34.0 | 26.6 | 31.4 | 221 | ✓ |
| yolo26l | FP16 | 35.2 | 27.3 | 39.6 | 277 | ✗ |
| yolo26l | INT8 PTQ, all 166 convolutions | 27.4 | 21.1 | 27.0 | 153 | ✓ |
| **yolo26l** | **INT8 + QAT, class branch FP16** | **34.9** | **27.3** | **28.9** | **167** | ✓ |
| **yolo26m** | **INT8 + QAT, class branch FP16** | **34.0** | **26.6** | **23.8** | **139** | ✓ |
| yolo26s | FP16 | 29.2 | 22.7 | 18.4 | 108 | ✓ |
| yolo26n | FP16 | 21.5 | 17.8 | 12.3 | 60 | ✓ |

- **yolo26l INT8 + QAT against yolo26m FP16:** +0.93 mAP50-95 on val (95% CI +0.60 to +1.27) and +0.74 on held-out
  test-dev (+0.43 to +1.10), from a paired image bootstrap with 2,000 resamples. The lead holds when yolo26m gets
  the same five extra training epochs (+0.67 val, +0.47 held-out).
- **yolo26m INT8 + QAT** keeps the accuracy of yolo26m FP16 (−0.01 val, +0.04 held-out; both intervals include
  zero) at 24% lower P99 and 37% less energy. It is the choice when a tracker or other work needs GPU headroom.
- yolo26s and yolo26n fit easily but give up 4.8 and 12.5 points of val mAP50-95 against the baseline.

<details>
<summary><b>All 14 configurations, the energy plot and all bootstrap intervals</b></summary>

<br>

| ID | Configuration | Val mAP | Val AP_S | Held-out mAP | Held-out AP_S | P50 (ms) | P99 (ms) | P99 range (ms) | Energy (mJ) | INT8 layers | Params / MACs |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| B | yolo26m FP16 (baseline) | 34.0 | 24.8 | 26.6 | 16.2 | 31.0 | 31.4 | 0.15 | 221 | 0% | 20.4M / 49.1G |
| B-FT | yolo26m FP16, 5 more epochs (control) | 34.3 | 25.0 | 26.8 | 16.4 | 31.0 | 31.3 | 0.08 | 221 | 0% | 20.4M / 49.1G |
| B-Q | yolo26m INT8 PTQ, all 112 convolutions | 30.6 | 23.5 | 23.9 | 15.6 | 21.6 | 21.9 | 0.24 | 125 | 84% | 20.4M / 49.1G |
| B-Q-C | yolo26m INT8 PTQ, class branch FP16 | 33.0 | 24.2 | 25.6 | 16.0 | 23.4 | 23.9 | 0.10 | 139 | 70% | 20.4M / 49.1G |
| **B-QAT** | **yolo26m INT8 + QAT, class branch FP16** | **34.0** | **24.7** | **26.6** | **16.3** | **23.4** | **23.8** | **0.22** | **139** | **70%** | **20.4M / 49.1G** |
| M0 | yolo26l FP16 | 35.2 | 25.9 | 27.3 | 16.7 | 39.2 | 39.6 | 0.11 | 277 | 0% | 24.8M / 62.4G |
| M0-FT | yolo26l FP16, 5 more epochs (control) | 35.4 | 26.1 | 27.6 | 16.9 | 39.1 | 39.6 | 0.02 | 276 | 0% | 24.8M / 62.4G |
| M1 | yolo26l INT8 PTQ, all 166 convolutions | 27.4 | 20.3 | 21.1 | 13.7 | 26.7 | 27.0 | 0.19 | 153 | 85% | 24.8M / 62.4G |
| M1-S8 | yolo26l INT8 PTQ, stride-8 branch FP16 | 33.5 | 24.7 | 26.0 | 16.4 | 28.2 | 28.5 | 0.07 | 165 | 81% | 24.8M / 62.4G |
| M1-C | yolo26l INT8 PTQ, class branch FP16 | 33.7 | 24.6 | 26.2 | 16.3 | 28.5 | 28.8 | 0.15 | 167 | 74% | 24.8M / 62.4G |
| M1-C19 | yolo26l INT8 PTQ, class branch and module 19 FP16 | 34.3 | 24.6 | 26.8 | 16.3 | 29.5 | 29.8 | 0.12 | 176 | 67% | 24.8M / 62.4G |
| **M1-QAT** | **yolo26l INT8 + QAT, class branch FP16** | **34.9** | **25.6** | **27.3** | **16.8** | **28.5** | **28.9** | **0.13** | **167** | **74%** | **24.8M / 62.4G** |
| S | yolo26s FP16 | 29.2 | 19.9 | 22.7 | 12.9 | 18.0 | 18.4 | 0.01 | 108 | 0% | 9.5M / 15.0G |
| N | yolo26n FP16 | 21.5 | 12.2 | 17.8 | 8.8 | 12.0 | 12.3 | 0.09 | 60 | 0% | 2.4M / 3.9G |

Accuracy columns are mAP50-95 and AP for small objects, in %. yolo26s and yolo26n use seed 0 only. The P99 range
is the spread across the three sessions.

<p align="center">
  <img src="figures/tradeoff_final_energy.png" width="560" alt="Validation mAP50-95 against net energy per frame for 14 YOLO26 configurations">
</p>

Paired image bootstrap, 2,000 resamples, seeds averaged:

| Comparison | Val Δ mAP50-95 (95% CI) | Held-out Δ mAP50-95 (95% CI) | Reading |
|:--|--:|--:|:--|
| M1-QAT − B | +0.93 [+0.60, +1.27] | +0.74 [+0.43, +1.10] | Quantized yolo26l beats yolo26m FP16 on both splits, at lower P99 and energy |
| M1-QAT − B-FT | +0.67 [+0.33, +0.99] | +0.47 [+0.18, +0.79] | The lead holds when yolo26m gets the same five extra epochs |
| M1-QAT − M1-C | +1.22 [+1.00, +1.45] | +1.14 [+0.96, +1.36] | QAT improves the mixed-precision INT8 engine at no latency cost |
| M1-C − B | −0.29 [−0.64, +0.05] | −0.40 [−0.74, −0.03] | Mixed precision without QAT does not beat yolo26m FP16 |
| B-QAT − B | −0.01 [−0.17, +0.14] | +0.04 [−0.12, +0.19] | QAT on yolo26m matches its FP16 accuracy |

More comparisons and the build-clock study are in [results/final_table.md](results/final_table.md). Every number
on this page is also a key in the files under [results/numbers/](results/numbers/).

</details>

## What made the difference

### 1. Keep 15 convolutions in FP16, not the whole head

YOLO26's one-to-one head has no NMS: it ranks class scores and keeps the top 300 boxes. With every convolution in
INT8 (M1), true matches on 548 val images barely drop (25,186 to 24,071), but duplicate boxes on objects that were
already detected rise from 726 to 14,884.

A sensitivity sweep on a separate 548-image selection subset
([`int8_sweep.py`](scripts/laptop/int8_sweep.py)) puts one part of the network back in FP16 at a time and measures
how much of the INT8 loss that wins back (yolo26l, seed 0):

| Kept in FP16 | Share of the INT8 loss won back |
|:--|--:|
| Class branch of the head (15 convolutions) | 78% |
| Whole detection head | 78% |
| Neck module 19 | 17% |
| Whole backbone (modules 0 to 10) | 4% |
| Box branch of the head | 0% |
| Any other single backbone or neck module | 0.3% or less |

Keeping only the class branch in FP16 (M1-C, 151 of 166 convolutions still INT8) brings duplicates back down to 970.
Ultralytics has applied the same fix to its end-to-end TensorRT 11 exports since 8.4.245
([#27775](https://github.com/ultralytics/ultralytics/pull/27775)).
A likely cause, not yet tested directly: INT8 error in the class logits changes which candidates make the top 300.
Recording the scores before the top-300 selection would test it.

<p align="center"><img src="figures/duplicate_detections.png" width="820" alt="Matched detections and false detections by type for yolo26l FP16, INT8 and QAT configurations"></p>
<p align="center"><img src="figures/layer_precision.png" width="820" alt="Which of the 166 convolutions run in INT8 and which in FP16 for three yolo26l INT8 configurations"></p>

#### How much of the loss comes from the calibrator

[`quantize_onnx.py`](scripts/laptop/quantize_onnx.py) raises ModelOpt's entropy histogram from its default of 128 bins
to 4,096, which clips activations harder. On the selection subset that causes most of the loss: 5.8 points, against
1.2 with the default (yolo26l, seed 0, workstation GPU, boxes counted at confidence 0.25).

| Calibration | Images | mAP50-95 (%), all INT8 | True matches | Duplicates | mAP50-95 (%), class branch FP16 |
|:--|--:|--:|--:|--:|--:|
| None (FP16) | | 27.0 | 14,421 | 387 | |
| Entropy, ModelOpt default (128 bins) | 128 | 25.8 | 11,750 | 140 | 26.4 |
| Max | 512 | 24.6 | 7,484 | 16 | 25.7 |
| Entropy, 4,096 bins | 128 | 23.9 | 12,728 | 2,107 | not run |
| Entropy, 4,096 bins (used on the board) | 512 | 21.2 | 13,804 | 6,641 | 25.7 |

- **The fix holds for all three calibrators.** With the class branch in FP16 they reach 25.7 to 26.4 mAP50-95, with
  13,883 to 14,178 true matches and 380 to 498 duplicates.
- **The way INT8 fails differs.** Ranges that are too tight let duplicates through. Ranges that are too wide lower
  the scores, so fewer correct boxes pass the threshold.
- **ModelOpt's default depends on image order.** It collects one image at a time, and the first one sets 97% of the
  185 activation ranges. Across four first images (three of them calibrated alone), mAP50-95 stayed between 25.8 and
  26.1, but true matches ran from 7,511 to 13,769.

The default rows were made with the `patch_entropy_bins` call in `quantize_onnx.py` turned off. All rows are in
[`calibrator_check.csv`](results/calibrator_check.csv).

### 2. QAT in the exact graph TensorRT will run

[`qat.py`](scripts/laptop/qat.py) reads the deployed M1-C ONNX file and places a fake quantizer on every tensor that
carries a Q/DQ pair there: convolution inputs, residual adds, concatenations, splits, pooling outputs and attention
products. Activation scales stay at their calibrated values (512 training images), BatchNorm statistics are frozen,
and per-channel weight scales are recomputed at each step. The trained weights are written back into the same ONNX
graph, so the engine keeps the same layers, the same INT8 count (151 of 166 convolutions) and the same latency
(28.9 ms against 28.8 ms P99).

Five epochs of QAT add 1.22 points of val mAP50-95 over post-training quantization alone. Five extra FP16 epochs
followed by the same quantization do much less: 25.9 on the selection subset, against 25.6 without them and 26.9
with QAT, which equals yolo26l FP16.

### 3. TensorRT timing caches remember the clock they were filled at

TensorRT picks kernels by timing them during the build and stores the winners in a timing cache. Engines built
from a cache first filled while the GPU ran near 1,005 MHz were slower at the 612 MHz cap than the same graphs
rebuilt with a fresh cache at 612 MHz: P99 rose by 2.4 to 3.0 ms for yolo26m and yolo26l in FP16 and by 0.4 to
0.6 ms for every INT8 engine. yolo26m FP16 measured 33.8 ms instead of 31.4 ms, which looks like a miss of the 33.3 ms budget.
Build engines, and fill their timing caches, at the power mode and clock you deploy at.

## Reusable tools

| Task | Script | Runs on |
|:--|:--|:--|
| Q/DQ INT8 ONNX with NVIDIA ModelOpt, plus FP16 variants (stride-8 branch, class branch, class branch and module 19, whole head) | [`quantize_onnx.py`](scripts/laptop/quantize_onnx.py) | workstation |
| Per-module INT8 sensitivity: drop the Q/DQ pairs of one module or regex group, build with TensorRT, score | [`int8_sweep.py`](scripts/laptop/int8_sweep.py) | workstation GPU |
| Copy the activation scales of chosen nodes from one calibration into another (for example max into entropy) | [`qdq_mix.py`](scripts/laptop/qdq_mix.py) | workstation |
| QAT that matches a deployed Q/DQ graph and writes the weights back into it | [`qat.py`](scripts/laptop/qat.py) | CUDA GPU |
| TensorRT engine build with a per-layer precision report from the Engine Inspector | [`build_engine.py`](scripts/board/build_engine.py) | Jetson |
| Whole-path P50/P99 latency with a per-stage CUDA-event breakdown, and energy per frame | [`bench_trt.py`](scripts/board/bench_trt.py) | Jetson |
| Paired image-bootstrap confidence interval for an mAP difference | [`bootstrap_ap.py`](scripts/laptop/bootstrap_ap.py) | any |

The board scripts (`scripts/board/` and `scripts/common.py`) need only PyTorch and TensorRT, not Ultralytics.
Energy readings need a power-window helper (`power_window.py`, found through `--power-dir`) that is not part of
this repo; without it, run `bench_trt.py` with `--no-power` for latency only.

## How it was measured

![Training, quantization and board measurement pipeline](figures/pipeline_final.png)

- **Input size.** 1920×1080 frames scale to 1024×576 without padding. At 640×640, 24.2% of val boxes would be under
  8 px tall (22.1% of pedestrians and people); at 1024×576 it is 7.0%
  ([`label_stats_val.md`](data/label_stats_val.md)).
- **Timed path.** A 1920×1080 RGB frame already in GPU memory, a bilinear letterbox on the GPU, the TensorRT engine,
  a copy of the 300×6 detections to the CPU, and box decoding on the CPU. 1,000 synchronized frames per engine per
  session, in three sessions with forward, reversed and rotated engine order.
- **Splits.**
  - `train` (6,471 images): the 30-epoch fine-tunes, the 5-epoch QAT runs and controls, and 512 seeded calibration
    images ([`calib_train512.txt`](data/calib_train512.txt)).
  - test-dev selection subset (548 images, [`testdev_sel548.txt`](data/testdev_sel548.txt)): every design choice,
    including the INT8 sweeps and the QAT recipe.
  - `val` (548 images) and the held-out rest of test-dev (1,062 images): scored only from the final board engines.

## Limitations

- **Two seeds.** yolo26m and yolo26l were trained with two seeds, yolo26s and yolo26n with one. The two seeds agree
  within 0.0 to 0.6 points of val mAP50-95 for every configuration except B-Q (1.7). The bootstrap intervals vary
  only the images, not the training run.
- **The gap depends on the images.** At an equal training budget, yolo26l leads yolo26m by 1.10 points on val, 0.75 on
  held-out test-dev and 0.3 on the selection subset. Results on a single split can mislead.
- **One calibrator on the board.** Every INT8 engine on the board uses the 4,096-bin entropy calibration. ModelOpt's
  default with the class branch in FP16 scored higher on the selection subset (26.4 against 25.7), so the INT8 PTQ
  rows may understate what INT8 can reach here.
- **One board.** All timings come from one Orin Nano, with GPU window medians of 610 to 611 MHz. Other units may differ
  in absolute latency.
- **A replayed frame.** Every timed run replays the same frame. Real flights add changing scene density and GPU work
  from a tracker; a flight test with a tracker running would show how much of the headroom remains.
- **Static images.** The duplicate-box counts come from single images. They do not measure track breaks or identity
  switches.
- **Hardware and dataset.** The INT8 gain depends on the GPU and its clock; a GPU with relatively faster FP16 kernels
  may gain less. Whether a compressed larger model beats the next size down depends on the dataset and on the gap
  between the two models, which is small on VisDrone.

## Quickstart

**Set up the workstation** with Python 3.12 and [uv](https://docs.astral.sh/uv/). The lockfile pins PyTorch 2.10
(CUDA 12.6), Ultralytics 8.4.14, NVIDIA ModelOpt 0.48 and TensorRT 10.11.0.33, and it is resolved for Windows,
where these steps ran. On Linux, `uv sync` rejects it; install the versions pinned in `pyproject.toml` instead.

```bash
uv sync --frozen
uv run --no-sync python scripts/laptop/download_data.py       # VisDrone2019-DET, YOLO26 weights, the timing frame
uv run --no-sync python scripts/laptop/make_pipeline_fig.py   # regenerate figures
uv run --no-sync python scripts/laptop/make_diagnostics_fig.py
```

**Benchmark on a Jetson** with JetPack 6 and TensorRT 10. Copy `data/frame_1920x1080.png` (made by
`download_data.py`) and your ONNX files to the board. The scripts check for the original measurement setup; on a
standard Jetson, set `SKIP_ENV_CHECKS=1` for the shell drivers and pass `--no-power --ignore-env` to `bench_trt.py`:

```bash
# FP16 and explicit-INT8 (Q/DQ) engines, with per-layer precision reports
SKIP_ENV_CHECKS=1 bash scripts/board/build_all.sh models/onnx/

# Whole-path P50/P99 latency over 1,000 synchronized frames
python3 scripts/board/bench_trt.py \
  --engine engines/yolo26l_vd30s0_qat_576x1024_qdq-cls_int8.engine \
  --session S1 --no-power --ignore-env
```

[REPRODUCE.md](REPRODUCE.md) walks through the full sequence: base fine-tuning on an L4, ONNX export and ModelOpt
calibration, selection sweeps, QAT, the 612 MHz rebuilds on the Jetson and the paired bootstrap.

## Repository layout

```text
├── data/         weight hashes, calibration list, selection split, box-size statistics
├── figures/      plots and diagrams
├── results/      benchmark and bootstrap tables, detection diagnostics, INT8 sweep results,
│                 and numbers/: every reported value as a generated key
├── scripts/
│   ├── common.py   letterbox, end-to-end decode and COCO export, shared by all machines
│   ├── laptop/     the workstation: export, quantization, sweeps, QAT, analysis, figures
│   ├── colab/      cloud GPU training and QAT jobs (Colab or an L4 VM)
│   └── board/      the Jetson: engine builds, latency and energy sessions, board accuracy
├── pyproject.toml
└── REPRODUCE.md
```

Script folders are named after the machine each script runs on. Names with `r612` refer to the engines rebuilt at
612 MHz with a fresh timing cache.

| On this page | Made by | Output |
|:--|:--|:--|
| Results tables and plots | [`summarize_final.py`](scripts/laptop/summarize_final.py), [`bench_trt.py`](scripts/board/bench_trt.py), [`score.py`](scripts/laptop/score.py) | [`final_table.md`](results/final_table.md), [`numbers_final.tex`](results/numbers/numbers_final.tex) |
| Bootstrap intervals | [`bootstrap_ap.py`](scripts/laptop/bootstrap_ap.py) | [`results/bootstrap/`](results/bootstrap/) |
| INT8 sensitivity table | [`int8_sweep.py`](scripts/laptop/int8_sweep.py) | [`int8_sweep_yolo26l_vd30s0_576x1024.csv`](results/int8_sweep_yolo26l_vd30s0_576x1024.csv) |
| Calibrator comparison | [`quantize_onnx.py`](scripts/laptop/quantize_onnx.py), [`score.py`](scripts/laptop/score.py), [`final_diagnostics.py`](scripts/laptop/final_diagnostics.py) | [`calibrator_check.csv`](results/calibrator_check.csv) |
| QAT against five extra FP16 epochs | [`qat.py`](scripts/laptop/qat.py), [`sel_keys.py`](scripts/laptop/sel_keys.py) | [`numbers_sel.tex`](results/numbers/numbers_sel.tex) |
| Timing caches and the clock | [`rebuild_r612.sh`](scripts/board/rebuild_r612.sh), [`clocks.py`](scripts/board/clocks.py) | [`final_table.md`](results/final_table.md) |
| Matched and duplicate boxes | [`final_diagnostics.py`](scripts/laptop/final_diagnostics.py), [`make_diagnostics_fig.py`](scripts/laptop/make_diagnostics_fig.py) | [`final_diagnostics.csv`](results/final_diagnostics.csv), [`duplicate_detections.png`](figures/duplicate_detections.png) |
| Pipeline diagram | [`make_pipeline_fig.py`](scripts/laptop/make_pipeline_fig.py) | [`pipeline_final.png`](figures/pipeline_final.png) |

## Configuration names

The figures and result files use short IDs. B is the medium model (the baseline), M is the large model,
and the suffix says what changed.

| ID | Model | Change |
|:--|:--|:--|
| B | yolo26m | FP16, the deployment baseline |
| B-FT | yolo26m | FP16 after five more epochs, the equal-budget control |
| B-Q | yolo26m | INT8 PTQ on all convolutions |
| B-Q-C | yolo26m | INT8 PTQ with the class branch in FP16 |
| B-QAT | yolo26m | B-Q-C after five epochs of QAT |
| M0 | yolo26l | FP16 |
| M0-FT | yolo26l | FP16 after five more epochs, the equal-budget control |
| M1 | yolo26l | INT8 PTQ on all convolutions |
| M1-S8 | yolo26l | INT8 PTQ with the stride-8 branch of the head in FP16 |
| M1-C | yolo26l | INT8 PTQ with the class branch in FP16 |
| M1-C19 | yolo26l | INT8 PTQ with the class branch and neck module 19 in FP16 |
| M1-QAT | yolo26l | M1-C after five epochs of QAT, the final configuration |
| S, N | yolo26s, yolo26n | FP16, the smaller alternatives |

## Citation

GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff). In BibTeX:

```bibtex
@misc{addagada2026yolo26jetson,
  title        = {{YOLO26} {INT8} on {Jetson Orin Nano}: Mixed-Precision {Q/DQ} and Graph-Matched {QAT} for {TensorRT}},
  author       = {Addagada, Harsha},
  year         = {2026},
  howpublished = {\url{https://github.com/H4rsh4/yolo26-jetson-int8}}
}
```

## License and data

- The code is released under [AGPL-3.0](LICENSE), the license of upstream
  [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/). The board scripts depend only on PyTorch and
  TensorRT. Quantization uses [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) (Apache-2.0).
- No VisDrone2019-DET images or annotations are included. `download_data.py` fetches them from upstream under the
  dataset authors' terms (Zhu et al., IEEE TPAMI 2022).
