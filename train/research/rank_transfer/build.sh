#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=train/research/rank_transfer
out=$(realpath -m "$1")
[[ ! -e "$out" ]]
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pu=$(realpath native/artifacts/rl/dependencies/Puff*/src)
cc -O3 -std=c11 -Wall -Wextra -Werror -Wno-unused-function -fPIC -c -Isim/abi -Itrain "$d/replay.c" -o "$tmp/replay.o"
cc -O3 -std=c11 -fPIC -c sim/abi/bopl_rl.c -o "$tmp/rl.o"
cc -O3 -std=gnu11 -march=native -ffast-math -fPIC -c -I"$pu" -Itrain "$d/proxy.c" -o "$tmp/proxy.o"
cc -O3 -std=c11 -Wall -Wextra -Werror -Wno-unused-function -fPIC -c -Itrain "$d/menu.c" -o "$tmp/menu.o"
cc -std=gnu11 -O3 -march=native -ffast-math -DX01_AIM_ONLY -fPIC -Itrain -c "$d/menu.c" -o "$tmp/aim.o"
cc -shared -Wl,-z,defs "$tmp/aim.o" "$tmp/replay.o" "$tmp/rl.o" "$tmp/proxy.o" "$tmp/menu.o" -lm -lpthread -ldl -o "$out"
