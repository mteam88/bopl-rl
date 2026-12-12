#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=train/research/fork_effect
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 BOPL_RL_FORM_BODY=1 BOPL_QUIET_OVERFLOW=1
unset PYTHONOPTIMIZE PYTHONPATH BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE
umask 077
if [[ $(ps -o ni= -p $$) -lt 15 ]]; then exec nice -n 15 bash "$d/run.sh" "$@"; fi
if [[ $# == 1 && $1 == --smoke ]]; then
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
    ulimit -t 150
else
    [[ $# == 2 && $1 == --pin && $2 =~ ^[0-9a-f]{64}$ ]] || exit 2
    out=$PWD/native/artifacts/rl/fork_effect00
    mkdir "$out"
    ulimit -t 2400
fi
cc -O3 -std=c11 -fPIC -shared -Wall -Wextra -Werror -Wno-unused-function -Isim/abi -Itrain "$d/effects.c" \
    "$PWD/native/artifacts/rl/menu00/x01.so" -Wl,-z,defs -lm -o "$out/effects.so"
taskset -c 8 native/artifacts/rl/venv/bin/python -B -u "$d/forks.py" "$out" "$@"
