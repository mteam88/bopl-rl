#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
unset BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE PYTHONPATH PYTHONOPTIMIZE
ulimit -t 185
exec nice -n15 taskset -c 9 native/artifacts/rl/venv/bin/python -B train/research/scene_play/play.py "$@"
