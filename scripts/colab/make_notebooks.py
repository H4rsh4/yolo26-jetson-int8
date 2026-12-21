"""Write one Colab notebook per VisDrone fine-tune into the Drive folder (synced by Google Drive for desktop).

  uv run --no-sync python scripts/colab/make_notebooks.py "G:/My Drive/yolo26_visdrone"
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
JOBS = [  # file stem, SIZES, SEEDS, expected time on an L4 (estimate)
    ("m2_train_1_l_s0", "l", "0", "yolo26l, seed 0", "5-7 h"),
    ("m2_train_2_l_s1", "l", "1", "yolo26l, seed 1", "5-7 h"),
    ("m2_train_3_m_s0", "m", "0", "yolo26m, seed 0", "4-6 h"),
    ("m2_train_4_m_s1", "m", "1", "yolo26m, seed 1", "4-6 h"),
    ("m2_train_5_ns_s0", "n s", "0", "yolo26n then yolo26s, seed 0", "3-5 h"),
]


def lines(text):
    rows = text.strip("\n").split("\n")
    return [r + "\n" for r in rows[:-1]] + [rows[-1]]


for stem, sizes, seeds, what, hours in JOBS:
    zipname = f"colab_results_l4_e30_{sizes.replace(' ', '')}{'' if seeds == '0' else '_s' + seeds}.zip"
    md = f"""# YOLO26 VisDrone fine-tune: {what}

One notebook per run, so the five runs go in parallel. **Runtime > Change runtime type: L4 GPU**, then
**Runtime > Run all**, and keep this tab open (and the laptop awake).

- Recipe: Ultralytics 8.4.14 from the COCO weights, 1024 px, 30 epochs, batch 4 accumulated to a nominal 64, AdamW
  (`optimizer=auto`). Tag `l4` names the GPU in the run name.
- Expected time on an L4: about {hours} (an estimate; the log prints each epoch's time).
- Checkpoints go to `My Drive/yolo26_visdrone/runs/train/` after every epoch. If the runtime disconnects, do **Run all**
  again (a new VM is fine): the run resumes from its last finished epoch.
- Result: `My Drive/yolo26_visdrone/{zipname}`, which also syncs to `G:\\My Drive\\yolo26_visdrone\\` on the laptop.
"""
    params = f"""# This notebook's run. Keep TAG fixed even if the runtime is another GPU: resuming finds the run by its name.
SIZES = "{sizes}"
SEEDS = "{seeds}"
EPOCHS = 30
BATCH = 4      # fits yolo26l at 1024 px in an L4's 24 GB; the nominal batch stays 64 through gradient accumulation
TAG = "l4"

from google.colab import drive
drive.mount("/content/drive")
import subprocess
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
print("GPU:", gpu)
if "L4" not in gpu:
    print("WARNING: not an L4. Runtime > Change runtime type > L4 GPU, unless you mean to resume on another GPU.")"""
    run = """!unzip -q -o /content/drive/MyDrive/yolo26_visdrone/colab_bundle.zip -d /content/project
!SIZES="{SIZES}" SEEDS="{SEEDS}" EPOCHS={EPOCHS} BATCH={BATCH} TAG={TAG} OLD_TAG={TAG} bash /content/project/scripts/colab/run_colab.sh"""
    nb = {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {"colab": {"provenance": [], "gpuType": "L4"}, "accelerator": "GPU",
                     "kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": lines(md)},
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines(params)},
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines(run)},
        ],
    }
    path = OUT / f"{stem}.ipynb"
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", path, "->", zipname)
