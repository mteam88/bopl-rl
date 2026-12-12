#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/../../.."
d=train/research/rv01
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BOPL_RL_FORM_BODY=1 BOPL_QUIET_OVERFLOW=1 BOPL_RL_BACKEND=rust BOPL_RL_INPROC_SPARE=0 BOPL_RL_NO_RECORD=1 BOPL_RL_WORLDS_PER_RUNTIME=1048576
unset PYTHONOPTIMIZE PYTHONPATH BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE
if [[ ${RV_PINNED:-} != yes ]]; then export RV_PINNED=yes; exec taskset -c 8 nice -n15 bash "$d/run.sh" "$@"; fi
umask 077
ulimit -t 4190
ulimit -f 65536
mkdir -p "$d/scratch"
export TMPDIR="$PWD/$d/scratch"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pu=$(realpath native/artifacts/rl/dependencies/Puff*/src)
export BOPL_RESEARCH_LIBRARY="$tmp/reversibility.so"
cc -O3 -std=c11 -Wall -Wextra -Werror -Wno-unused-function -fPIC -c -Isim/abi -Itrain "$d/screen.c" -o "$tmp/rv.o"
cc -O3 -std=c11 -fPIC -c sim/abi/bopl_rl.c -o "$tmp/rl.o"
cc -O3 -std=gnu11 -march=native -ffast-math -fPIC -c -I"$pu" -Itrain train/policy_eval.c -o "$tmp/policy.o"
cc -shared "$tmp/rv.o" "$tmp/rl.o" "$tmp/policy.o" -Wl,-z,defs -lm -lpthread -ldl -o "$BOPL_RESEARCH_LIBRARY"
timeout 4195 native/artifacts/rl/venv/bin/python -B -u "$d/play.py" "$@"
