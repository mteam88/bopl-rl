#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
umask 077
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONOPTIMIZE
export TMPDIR="$PWD/train/research/risk_pilot"
if [[ $# == 1 && "$1" == test ]]; then
    exec nice -n19 taskset -c 7 timeout -k 5s 120s native/artifacts/rl/venv/bin/python -B -m unittest discover -s train/research/risk_pilot -v
fi
if [[ "${1:-}" == fit || "${1:-}" == score ]]; then
    exec nice -n19 taskset -c 7 timeout -k 5s 45m native/artifacts/rl/venv/bin/python -B -u train/research/risk_pilot/driver.py "$@"
fi
exec nice -n19 taskset -c 7 timeout -k 5s 3h native/artifacts/rl/venv/bin/python -B -u train/research/risk_pilot/extract.py "$@"
