#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=train/research/rank_replica
py=native/artifacts/rl/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' BOPL_QUIET_OVERFLOW=1 BOPL_RL_FORM_BODY=1
unset BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE PYTHONOPTIMIZE PYTHONPATH
umask 077
[[ $# == 4 && $1 == --out && $3 == --pin && $4 =~ ^[0-9a-f]{64}$ ]] || exit 2
[[ $(nice -n 15 "$py" -B "$d/panel.py") == "$4" ]] || { echo 'input pin mismatch' >&2; exit 1; }
out=$(realpath -m "$2")
mkdir "$out"
export BOPL_RESEARCH_LIBRARY="$out/rank.so"
cp native/artifacts/rl/rank01/rank.so "$BOPL_RESEARCH_LIBRARY"
[[ $(sha256sum "$out/rank.so" | cut -d' ' -f1) == e99de62111b6ea5dd600cc2241bcfd09735240120898c93a9ea43728d94a3d3a ]]
ulimit -t 14400
train/research/rank_next/preflight.sh "$BOPL_RESEARCH_LIBRARY"
nice -n 15 "$py" -B -u "$d/trial.py" --out "$out" --pin "$4"
