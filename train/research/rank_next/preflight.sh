#!/usr/bin/env bash
# No fresh evaluation: discard all searches on raw replay and smoke histories.
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=train/research/rank_next
unset BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE PYTHONOPTIMIZE
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' BOPL_QUIET_OVERFLOW=1 BOPL_RL_FORM_BODY=1
export BOPL_RESEARCH_LIBRARY="${1:-$tmp/gate.so}"
if [[ $# == 0 ]]; then "$d/build.sh" "$BOPL_RESEARCH_LIBRARY"; fi
export BOPL_RESEARCH_LIBRARY="$(realpath -e "$BOPL_RESEARCH_LIBRARY")"
nice -n 15 cc -std=c11 -O3 -Wall -Wextra -Werror -Wno-unused-function -Isim/abi -Itrain -fPIC -shared "$d/trace.c" "$BOPL_RESEARCH_LIBRARY" -Wl,-z,defs -lm -o "$tmp/trace.so"
nice -n 15 native/artifacts/rl/venv/bin/python -u "$d/preflight.py" "$tmp/trace.so"
