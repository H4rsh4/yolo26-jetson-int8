# Repeating the experiments

Use a fresh working copy. The scripts reuse existing models and scores by name. Keep fresh runs
separate from prior results. The published numbers describe one particular board and set of checkpoints.
New training, engine builds and timing runs can give different results.

### 1. Prepare the laptop and data

The lockfile targets Windows, Python 3.12, CUDA 12.6 PyTorch and TensorRT 10.11.0.33.
Use Git Bash, uv and a compatible NVIDIA GPU for the laptop TensorRT diagnostics. Run the
following from the project root. Define `pyjob` again if you start a new laptop shell.

```bash
uv sync --frozen
pyjob() { uv run --no-sync python "$@"; }
pyjob scripts/laptop/download_data.py
sha256sum -c data/weights.sha256
pyjob scripts/laptop/final_inputs.py split
pyjob scripts/colab/make_bundle.py --final
```

Check `data/frame_1920x1080.source.txt` for `0000001_02999_d_0000005.jpg`.
The split helper copies the listed images from `datasets/VisDrone/images/test` into
`testdev_sel548`, and the complement into `testdev_holdout`. It runs `make_coco_gt.py`
for validation and both subsets, using `labels/test` for each subset. Confirm 548, 548
and 1,062 images respectively. The calibration list contains 512 training images.

### 2. Train the six base models on an L4

Extract `colab_bundle.zip` into its own working directory on a Linux GPU VM or Colab with
CUDA PyTorch. From that directory, run the two jobs in sequence. The optional comparison
to the November pilot is disabled by setting both tags to `l4`.

```bash
export TAG=l4 OLD_TAG=l4 EPOCHS=30 BATCH=4 ALLOW_NO_DRIVE=1 OUT="$PWD/training_output"
SIZES="l m" SEEDS="0 1" bash scripts/colab/run_colab.sh
SIZES="n s" SEEDS=0 bash scripts/colab/run_colab.sh
```

Save both result ZIPs from `training_output/` before ending the runtime. Extract them into the laptop project
so that, for example, `runs/train/l_vd_e30_s0_l4/weights/last.pt` exists.

### 3. Export, calibrate and evaluate the selection subset on the laptop

```bash
pyjob scripts/laptop/prepare_onnx.py
pyjob scripts/laptop/export_onnx.py --weights weights/yolo26m.pt
pyjob scripts/laptop/quantize_onnx.py --onnx models/onnx/yolo26l_vd30s{0,1}_576x1024.onnx --variants qdq-c19 qdq-cs8 qdq-head
pyjob scripts/laptop/count_macs.py
bash scripts/laptop/sweep_int8_yolo26l.sh
bash scripts/laptop/sweep_int8_c19_yolo26m.sh
pyjob scripts/laptop/qat.py amax --ref models/onnx/yolo26{l,m}_vd30s{0,1}_576x1024_qdq-cls.onnx
pyjob scripts/laptop/qat_bundle.py --sizes l m
```

`prepare_onnx.py` creates the base graphs and the `qdq`, `qdq-s8` and `qdq-cls` variants.
The separate COCO export is the canary. The extra large-model variants test class plus
module 19, class plus stride 8 and the whole head. Only the first goes to the board.
The sweeps use the selection subset. The archived medium PTQ selection score (`results/numbers/numbers_sel.tex`)
has only seed 0. A complete new run can produce both seeds.

### 4. Run QAT and the controls on an L4

Extract `qat_bundle.zip` on the training VM. Set `DATASET` to the absolute path of the
converted VisDrone directory from step 2. Use a fresh shell and the extracted QAT directory.

```bash
export TAG=l4
bash scripts/colab/qat_chain.sh
SIZE=m SIM=graph SEEDS="0 1" EPOCHS=5 LR0=1e-5 BATCH=4 bash scripts/colab/run_qat.sh
```

The chain runs a pilot, large-model QAT and both floating-point controls. The final command
trains medium-model QAT. Copy the result ZIPs back and extract into the laptop project.
Each five-epoch job should provide `runs/qat/<job>/weights/last.pt`. Run the following on the laptop.

```bash
pyjob scripts/laptop/final_inputs.py export --list
pyjob scripts/laptop/final_inputs.py export
pyjob scripts/laptop/make_board_bundle.py --final --list
pyjob scripts/laptop/make_board_bundle.py --final
```

The export helper uses the class-FP16 graph of the same size and seed with `qat.py export`.
It stages `_qat_576x1024_qdq-cls.onnx` and `_ft_576x1024.onnx` after the seed in `models/onnx/`.
`qat.py eval` scores QAT, the floating-point control and the quantized control on the selection subset.
The board bundle requires the COCO canary and the 26 VisDrone exports listed below.

| Size | Seeds | Graphs for each seed | Total |
|---|---|---|---|
| n, s | 0 | FP16 | 2 |
| m | 0, 1 | FP16, all-INT8 convolutions, class-FP16, FT, QAT | 10 |
| l | 0, 1 | Same five plus stride-8 FP16 and class + module 19 FP16 | 14 |

### 5. Build and measure on the Jetson Orin Nano

> **Standalone Jetson Note (JetPack 6 / TensorRT 10):** The steps below document the exact isolated measurement protocol used for the reported numbers: a shared Jetson Orin Nano that ran everything inside a container named `lpcv` (15 W, `nvpmodel` mode 0), with a system-wide tegrastats log and a `power_window.py` energy helper. On a standalone Jetson Orin Nano without the `lpcv` container or `power_window.py`, prefix shell scripts with `SKIP_ENV_CHECKS=1` and pass `--no-power --ignore-env` to `scripts/board/bench_trt.py`.

Ensure exclusive access to the board in 15 W mode (`nvpmodel -q`). Before each block check
users, load and processes on the host and confirm zero GPU load (the shared tegrastats log inside
`lpcv`, or `tegrastats`). Stop if busy or if the 15 W cap is absent. Use an
empty project location under `~/project`. Preserve existing engines and results. Transfer `board_bundle.tar.gz`, extract it in
the project and verify `sha256sum -c --quiet SHA256SUMS` there.

For each block, record `bash scripts/board/host_check.sh before ID` on the host, enter
`lpcv` and use the project directory. Run one block at a time in the foreground.
Exit the container and record `bash scripts/board/host_check.sh after ID`. The timer uses
`power_window.py` and the shared tegrastats log for energy. Use one connection during timing.

| Block inside lpcv | Check |
|---|---|
| `bash scripts/board/build_all.sh` | Build the 26 original names and `yolo26m_576x1024_fp16.engine`. Check zero failures. |
| `bash scripts/board/rebuild_r612.sh --list` | The script discovers 26 existing VisDrone engines and their matching ONNX files. |
| `bash scripts/board/rebuild_r612.sh` | Build 26 `_r612_` twins using a separate initially empty `timing_r612.cache` at the 612 MHz cap. Check zero failures. |
| `bash scripts/board/session_r612.sh --session FS2` | Forward order. Each session includes the canary, 14 rebuilt seed-0 models, two controls and a final B drift check. |
| `bash scripts/board/session_r612.sh --session FS3 --reverse` | Reverse order. |
| `bash scripts/board/session_r612.sh --session FS4 --rotate 8` | Rotated order. |
| `bash scripts/board/run_eval.sh --session FE2 engines/*_r612_*.engine` | 26 validation passes, 548 images each. |
| `bash scripts/board/eval_testdev.sh --session FT` | 26 holdout passes, 1,062 images each. |

Allow at least five minutes after builds and ten minutes of GPU idle before timing.
Separate the sessions in time. Recheck isolation and wait for each session’s completion
message. The controls are the original seed-0 medium FP16 and large QAT engines.
A new run creates both under current conditions. The build-clock comparison in `results/final_table.md` uses historical observations
that cannot be recreated from current clock settings. The earlier medium engine came
from an earlier measurement round at about 1,005 MHz. The earlier large QAT engine used the inherited cache after the cap
was restored. Only engines actually timed at both clocks contribute operating-clock ratios.

### 6. Analyze locally

Copy the board’s `results/board` directory to `results_incoming/final2/board` on the laptop.
From the laptop project root run `INCOMING=results_incoming/final2/board bash scripts/laptop/analyze_board_results.sh`.
With data already merged, omit `INCOMING`. The script checks convolution counts, computes
detection errors, scores predictions and runs 16 paired comparisons with 2,000 resamples
each. It writes new summaries and plots to `results/reanalysis/`. Bootstrap summaries go
to `results/bootstrap/`. Never reuse scores or intervals across different checkpoints.

The number files go to `results/reanalysis/numbers/`. `BOOT=0` reuses previously computed intervals
for those same predictions.
