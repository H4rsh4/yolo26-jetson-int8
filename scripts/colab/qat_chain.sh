#!/usr/bin/env bash
# GPU VM: the whole QAT training list in one go, one job after another on the one GPU (quota 1).
#   1. pilot (yolo26l, seed 0, 1 epoch on 10% of train): speed and memory, about 15 min
#   2. yolo26l QAT in the M1-C structure, seeds 0 and 1, 5 epochs, lr 1e-5            (the candidate)
#   3. yolo26m, the same 5-epoch fine-tune without quantizers, seeds 0 and 1           (equal training budget for m)
#   4. yolo26l, the same 5-epoch fine-tune without quantizers, seeds 0 and 1           (control: QAT or more training)
# Each step writes its own zip under $OUT; finished seeds are skipped when the chain is started again.
# Stops at the first failure (set -e). Never shuts the VM down: copy the zips off first.
#
#   cd ~/qat && DATASET=<VisDrone folder> nohup setsid bash scripts/colab/qat_chain.sh > ~/qat_chain.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${DATASET:?set DATASET to the VisDrone folder on this VM}"
export DATASET
COMMON=(EPOCHS=5 LR0=1e-5 BATCH=4 SEEDS="0 1")
step() { echo; echo "######## $(date -u +%FT%TZ) $*"; env "$@" bash scripts/colab/run_qat.sh; }

step PILOT=1 SIZE=l SIM=graph
step "${COMMON[@]}" SIZE=l SIM=graph
step "${COMMON[@]}" SIZE=m SIM=none
step "${COMMON[@]}" SIZE=l SIM=none
echo; echo "######## $(date -u +%FT%TZ) QAT CHAIN DONE"; ls -la "${OUT:-$HOME/qat_out}"/*.zip
