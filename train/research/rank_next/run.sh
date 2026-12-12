#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=train/research/rank_next
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' BOPL_QUIET_OVERFLOW=1 BOPL_RL_FORM_BODY=1
unset BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE PYTHONOPTIMIZE
umask 077
args=()
if [[ $# == 0 ]]; then
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
else
    [[ $# == 2 && $1 == --out ]] || exit 2
    out=$(realpath -m "$2")
    mkdir "$out"
    args=(--out "$out")
fi
export BOPL_RESEARCH_LIBRARY="$out/rank.so"
"$d/build.sh" "$BOPL_RESEARCH_LIBRARY"
if (( $# )); then "$d/preflight.sh" "$BOPL_RESEARCH_LIBRARY"; fi
ulimit -t 10800
nice -n 15 native/artifacts/rl/venv/bin/python -u "$d/play.py" "${args[@]}"
