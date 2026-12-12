#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
umask 077
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONOPTIMIZE
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cpu=(taskset -c 6 nice -n19)
"${cpu[@]}" cc -O3 -std=c11 -fPIC -shared -Wall -Wextra -Werror -Wno-unused-function -Isim/abi -Itrain \
   train/research/tactical/forecast.c "$PWD/native/artifacts/rl/menu00/x01.so" -Wl,-z,defs -lm -o "$tmp/forecast.so"
"${cpu[@]}" native/artifacts/rl/venv/bin/python -B -u train/research/first_effect/fe01.py "$tmp/forecast.so" "$@"
