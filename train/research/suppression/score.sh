#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 BOPL_RESEARCH_LIBRARY="$tmp/libbopl_research.so"
nice -n 15 make -s OUT="$tmp" PUFFERLIB="$(realpath native/artifacts/rl/dependencies/Puff*/src)" research >&2
nice -n 15 native/artifacts/rl/venv/bin/python train/research/suppression/report.py "$@"
