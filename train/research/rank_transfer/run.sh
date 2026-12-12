#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=train/research/rank_transfer
py=native/artifacts/rl/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' BOPL_QUIET_OVERFLOW=1 BOPL_RL_FORM_BODY=1
unset BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE PYTHONOPTIMIZE PYTHONPATH
umask 077
if [[ $(ps -o ni= -p $$) -lt 15 ]]; then exec nice -n 15 bash "$d/run.sh" "$@"; fi
if [[ $# == 1 && $1 == --smoke ]]; then
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    export BOPL_RESEARCH_LIBRARY="$tmp/x01.so"
    "$d/build.sh" "$BOPL_RESEARCH_LIBRARY"
    pin=$("$py" -B "$d/xpanel.py" "$BOPL_RESEARCH_LIBRARY")
    echo "Input pin $pin"
    ulimit -t 150
    "$py" -B -u "$d/trial.py" --pin "$pin"
else
    [[ $# == 2 && $1 == --pin && $2 =~ ^[0-9a-f]{64}$ ]] || exit 2
    out=$PWD/native/artifacts/rl/rank_transfer01
    mkdir "$out"
    export BOPL_RESEARCH_LIBRARY="$out/x01.so"
    "$d/build.sh" "$BOPL_RESEARCH_LIBRARY"
    ulimit -t 5400
    exec "$py" -B -u "$d/trial.py" --out "$out" --pin "$2"
fi
