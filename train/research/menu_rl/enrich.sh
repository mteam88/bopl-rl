#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 BOPL_RL_FORM_BODY=1 BOPL_QUIET_OVERFLOW=1
unset BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE PYTHONOPTIMIZE PYTHONPATH
umask 077
ulimit -t 900
exec taskset -c 8 native/artifacts/rl/venv/bin/python -B -u train/research/menu_rl/enrich.py
