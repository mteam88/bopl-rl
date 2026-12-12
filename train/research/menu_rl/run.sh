#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=train/research/menu_rl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' BOPL_QUIET_OVERFLOW=1 BOPL_RL_FORM_BODY=1
unset BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE PYTHONOPTIMIZE PYTHONPATH
umask 077
if [[ $(ps -o ni= -p $$) -lt 15 ]]; then exec nice -n 15 bash "$d/run.sh" "$@"; fi
if [[ $# == 1 && $1 == --smoke ]]; then
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
    set --
    ulimit -t 90
else
    [[ $# == 2 && $1 == --pin && $2 =~ ^[0-9a-f]{64}$ ]] || exit 2
    out=$PWD/native/artifacts/rl/menu00
    mkdir "$out"
    ulimit -t 1600
fi
export BOPL_RESEARCH_LIBRARY="$out/x01.so"
train/research/rank_transfer/build.sh "$BOPL_RESEARCH_LIBRARY"
native/artifacts/rl/venv/bin/python -B -u "$d/collect.py" "$@"
