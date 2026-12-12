#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=train/research/proposals
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' BOPL_QUIET_OVERFLOW=1 BOPL_RL_FORM_BODY=1
export BOPL_RESEARCH_LIBRARY="$tmp/probe.so"
pu=$(realpath native/artifacts/rl/dependencies/Puff*/src)
nice -n 15 cc -O3 -std=c11 -Wall -Wextra -Werror -Wno-unused-function -fPIC -c -Isim/abi -Itrain "$d/probe.c" -o "$tmp/probe.o"
nice -n 15 cc -O3 -std=c11 -fPIC -c sim/abi/bopl_rl.c -o "$tmp/rl.o"
nice -n 15 cc -O3 -std=gnu11 -march=native -ffast-math -fPIC -c -I"$pu" -Itrain train/policy_eval.c -o "$tmp/policy.o"
nice -n 15 cc -shared "$tmp/probe.o" "$tmp/rl.o" "$tmp/policy.o" -lm -lpthread -ldl -o "$BOPL_RESEARCH_LIBRARY"
nice -n 15 native/artifacts/rl/venv/bin/python "$d/probe.py" "$@"
