#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec nice -n19 taskset -c 7 env CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    native/artifacts/rl/venv/bin/python -B "train/research/archive_q32/${1:-audit.py}"
