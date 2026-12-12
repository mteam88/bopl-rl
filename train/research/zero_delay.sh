#!/usr/bin/env bash
# Reproduce the six local continuations in docs/ZERO_DELAY.md, from the repo root.
set -euo pipefail
A=$PWD/native/artifacts/rl
D=${1:?Specify a new output directory}
mkdir "$D"
export PYTHONPATH=${PUFFDIR:-$(realpath "$A"/dependencies/Puff*)}
export BOPL_RL_BACKEND=rust BOPL_RL_FORM_BODY=1 BOPL_RL_NO_RECORD=1 BOPL_QUIET_OVERFLOW=1
export BOPL_ROLLOUT_BF16=0 BOPL_TRAIN_BF16=0 BOPL_ENV_THREADS=10 OPENBLAS_NUM_THREADS=1
export BOPL_RL_GAME=$A/libbopl_sim.so BOPL_RL_BOOTSTRAP=$PWD/native/fixtures/movement.rep
run() {
    local name=$1 delay=$2 seed=$3
    shift 3
    "$A/venv/bin/python" -u train/train.py --output "$D/${name}_$seed" --steps 12288000 \
        --seed "$seed" --learner-delay "$delay" --game "$BOPL_RL_GAME" \
        --workers 128 --buffers 4 --banks 4 --historical-every 2 --training-maps training-111 \
        --episode-ticks 10800 --loadout-pool all --loadout-kits native/data/lineups-human-mix.txt \
        --loadout-kits-share 0.30 --opponents league --opponents-file league/train_pool_v5_h512.json \
        --bank-groups all,all,pinned,forgotten --pinned-opponents auto --pinned-mirror --pool-size 24 \
        --pfsp-f curriculum --pfsp-p 2.5 --pfsp-window 512 --pfsp-retire-low 0.04 \
        --snapshot-interval 15000000 --opponent-timeout 25000000 --scripted-roster rusher-hard \
        --scripted-banks 1 --scripted-share-min 0.15 --scripted-share-max 0.20 --scripted-elo rusher-hard=0 \
        --encoder v4 --hidden 512 --layers 1 --aim-fourier 4 --aim-ar 1 --v4-set-dim 128 \
        --v4-set-inner 64 --v4-flat-dim 256 --v4-ffn-dim 512 --v4-critic-dim 512 \
        --v4-critic-privileged 1 --v4-mean-pool 1 --v4-ablate 112 --v4-ent-attn 4 \
        --v4-pre-ffn-dim 512 --v4-critic-bins 21 --v4-belief-aux 1 --v4-geo-ext 1 \
        --v4-full-rows 0 --v4-row-budget 6,12,18,8 --optimizer muon-adamw --learning-rate 0.00002 \
        --adam-lr 0.00001 --weight-decay 0.00015 --anneal-lr-fix 1 --prio-beta-fix 1 --vf-coef 0.5 \
        --horizon 128 --learner-passes 1 --minibatch-div 2 --reward-kill 0.2883693237829292 \
        --reward-timeout -1 --style styles/offense_kill_12_fast.toml --style-fade-steps 1000000000000000000 \
        --no-eval --no-in-run-rating --checkpoint-every 1000000000 --entropy 0.0005 --entropy-floor .0002 \
        --entropy-head-scale 0.015,1.2,0.2 --entropy-free-rows 1 --gae-lambda .9 \
        --init-weights "$A/v5_h512_142b/v5-142b-ema.bin" "$@" > "$D/${name}_$seed.log" 2>&1
}
for seed in 12201 12202; do
    run base9 9 "$seed"
    run base0 0 "$seed"
    run shared0 0 "$seed" --shared-actor
done
