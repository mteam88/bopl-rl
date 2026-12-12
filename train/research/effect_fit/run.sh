#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=train/research/effect_fit
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 BOPL_RL_FORM_BODY=1 BOPL_QUIET_OVERFLOW=1
unset PYTHONOPTIMIZE PYTHONPATH BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE
umask 077
if [[ $(ps -o ni= -p $$) -lt 15 ]]; then exec nice -n 15 bash "$d/run.sh" "$@"; fi
ulimit -t 1200
exec taskset -c 9 native/artifacts/rl/venv/bin/python -B -u "$d/run.py" "$@"
