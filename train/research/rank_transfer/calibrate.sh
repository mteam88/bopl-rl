#!/bin/bash
# No installed outputs. Keep the compiler and replay on a single CPU at nice 15.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $(ps -o ni= -p $$) -lt 15 ]]; then exec nice -n 15 bash train/research/rank_transfer/calibrate.sh; fi
unset BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' BOPL_QUIET_OVERFLOW=1 BOPL_RL_FORM_BODY=1
d=train/research/rank_transfer
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export BOPL_RESEARCH_LIBRARY="$tmp/x01.so"
pu=$(realpath native/artifacts/rl/dependencies/Puff*/src)
cc -O3 -std=c11 -Wall -Wextra -Werror -Wno-unused-function -fPIC -c -Isim/abi -Itrain "$d/replay.c" -o "$tmp/replay.o"
cc -O3 -std=c11 -fPIC -c sim/abi/bopl_rl.c -o "$tmp/rl.o"
cc -O3 -std=gnu11 -march=native -ffast-math -fPIC -c -I"$pu" -Itrain "$d/proxy.c" -o "$tmp/proxy.o"
cc -shared "$tmp/replay.o" "$tmp/rl.o" "$tmp/proxy.o" -lm -lpthread -ldl -o "$BOPL_RESEARCH_LIBRARY"
(ulimit -t 135; native/artifacts/rl/venv/bin/python -B -u "$d/calibrate.py")
