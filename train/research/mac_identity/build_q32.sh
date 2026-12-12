#!/bin/bash
# Keep every generated artifact outside the checkout.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[[ $(ps -o ni= -p $$) -ge 15 && $(nproc) = 1 ]]
tmp=$(realpath "$1")
[[ -d "$tmp" && ! -e "$tmp/q32" ]]
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=1 BOPL_GAME_DATA="$PWD/game/native"
cargo build --offline --locked -j1 --release --features q32 --manifest-path native/Cargo.toml \
    --target-dir "$tmp/q32" --lib
sha256sum "$tmp/q32/release/libbopl_sim.so"
