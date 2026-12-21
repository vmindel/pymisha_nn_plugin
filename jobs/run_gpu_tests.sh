#!/bin/bash
#BSUB -J pymisha_nn_gpu_test
#BSUB -q short-gpu
#BSUB -gpu "num=1:j_exclusive=no:gmem=16G"
#BSUB -R "rusage[mem=32000]"
#BSUB -M 32000
#BSUB -R "affinity[thread*4]"
#BSUB -oo /home/labs/barkailab/vovam/VOVA_MODULES/pymisha_nn/logs/gpu_test.%J.log
#BSUB -eo /home/labs/barkailab/vovam/VOVA_MODULES/pymisha_nn/logs/gpu_test.%J.err
set -euo pipefail

PY=/home/labs/barkailab/vovam/miniconda/envs/seqtfun031/bin/python
PROJ=/home/labs/barkailab/vovam/VOVA_MODULES/pymisha_nn
VPLOT=/home/labs/barkailab/vovam/KLF_paper_analysis/cherimoya_trial/vplot2d

export PYTHONNOUSERSITE=1
export TORCHDYNAMO_DISABLE=1
export OMP_NUM_THREADS=4
export PYTHONPATH="${PROJ}:${PROJ}/tests:${VPLOT}:${PYTHONPATH:-}"

cd "${PROJ}"
mkdir -p logs
rm -f "${PROJ}/logs/gpu_test.done"

echo "=== Host & GPU ==="
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "=== Python / Packages ==="
$PY -c "import torch, pymisha, cherimoya; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available(), 'pymisha', pymisha.__version__)"

echo "=== Running full GPU verification suite ==="
$PY -u tests/run_all.py

echo "DONE" > "${PROJ}/logs/gpu_test.done"
