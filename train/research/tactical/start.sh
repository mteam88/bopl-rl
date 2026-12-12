#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
umask 077
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONOPTIMIZE
d=train/research/tactical
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -O3 -std=c11 -fPIC -shared -Wall -Wextra -Werror -Wno-unused-function -Isim/abi -Itrain \
   "$d/forecast.c" "$PWD/native/artifacts/rl/menu00/x01.so" -Wl,-z,defs -lm -o "$tmp/forecast.so"
taskset -c 8 nice -n15 native/artifacts/rl/venv/bin/python -B -u "$d/rescue.py" "$tmp/forecast.so" "$@"
