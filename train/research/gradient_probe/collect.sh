#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
a=native/artifacts/rl
d=train/research/gradient_probe
out=$a/gradient_probe
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
[[ ! -e PAUSE && ! -e $a/PAUSE && ! -e $a/horizon01/PAUSE ]]
mkdir "$out"
cc -O3 -std=gnu11 -march=native -ffp-contract=off -fPIC -shared -I"$(realpath "$a"/dependencies/Puff*/src)" -Itrain "$d/tap.c" -lm -o "$out/tap.so"
"$a/venv/bin/python" -B "$d/collect.py"
