#!/bin/bash
set -eu
systemd-run --user --unit="bopl-d01-probe-$1-$(date +%s)" --collect --wait --pipe -p Nice=10 -p KillMode=control-group -p Restart=no -p RuntimeMaxSec=350 -p TimeoutStopSec=8 -p MemoryMax=16G --working-directory="$PWD" env -i HOME="$HOME" PATH=/usr/local/bin:/usr/bin:/bin OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1 NVIDIA_TF32_OVERRIDE=0 CUDA_VISIBLE_DEVICES=0 native/artifacts/rl/venv/bin/python -B train/research/response_debug/probe.py "$@"
