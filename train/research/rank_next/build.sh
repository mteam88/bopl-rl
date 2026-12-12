#!/usr/bin/env bash
# Build a private research binding, never overwrite the installed library.
set -euo pipefail
out=$(realpath -m "${1:?usage: build.sh OUTPUT.so}")
cd "$(dirname "$0")/../../.."
if [[ $out == "$(realpath -m native/artifacts/rl/libbopl_research.so)" ]]; then
  echo 'Use a private output path' >&2; exit 2
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pu=$(realpath native/artifacts/rl/dependencies/Puff*/src)
nice -n 15 cc -O3 -std=c11 -Wall -Wextra -Werror -Wno-unused-function -fPIC -c -Isim/abi -Itrain train/research/rank_next/gate.c -o "$tmp/gate.o"
nice -n 15 cc -O3 -std=c11 -fPIC -c sim/abi/bopl_rl.c -o "$tmp/rl.o"
nice -n 15 cc -O3 -std=gnu11 -march=native -ffast-math -fPIC -c -I"$pu" -Itrain train/policy_eval.c -o "$tmp/policy.o"
nice -n 15 cc -shared "$tmp/gate.o" "$tmp/rl.o" "$tmp/policy.o" -lm -lpthread -ldl -o "$out"
