#!/usr/bin/env bash
# Match make research's CPU compilation without touching its objects or output.
set -euo pipefail
[[ $# == 1 || ( $# == 2 && $2 == --synthetic ) ]] || { echo 'usage: build.sh NEW_OUTPUT.so [--synthetic]' >&2; exit 2; }
out=$(realpath -m "$1")
[[ ! -e "$out" ]] || { echo "refusing to replace $out" >&2; exit 1; }
cd "$(dirname "$0")/../../.."
d=train/research/delta_fork
src=fork.c
if [[ ${2:-} == --synthetic ]]; then src=fixture.c; fi
puff=(native/artifacts/rl/dependencies/Puff*/src)
[[ ${#puff[@]} == 1 && -d ${puff[0]} ]]
tmp=$(mktemp -d "$(dirname "$out")/.delta.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
cc=(nice -n 19 "${CC:-cc}" -O3 -fPIC)
"${cc[@]}" -std=c11 -Wall -Wextra -Werror -Wno-unused-function -Isim/abi -Itrain -c "$d/$src" -o "$tmp/eval.o"
"${cc[@]}" -std=c11 -Wall -Wextra -Werror -c sim/abi/bopl_rl.c -o "$tmp/abi.o"
"${cc[@]}" -std=gnu11 -march=native -ffast-math -I"${puff[0]}" -Itrain -c train/policy_eval.c -o "$tmp/policy.o"
"${cc[@]}" -shared -Wl,-z,defs "$tmp"/*.o -lm -lpthread -ldl -o "$tmp/private.so"
ln "$tmp/private.so" "$out"
