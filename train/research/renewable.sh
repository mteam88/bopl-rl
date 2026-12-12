#!/usr/bin/env bash
# Matched fresh generalists. Run from repo root; pass a new output directory.
set -euo pipefail
A=$PWD/native/artifacts/rl
D=${1:?Specify a new output directory}
mkdir -p "$D"
export PYTHONPATH=${PUFFDIR:-$(realpath "$A"/dependencies/Puff*)}
export BOPL_RL_BACKEND=rust BOPL_RL_FORM_BODY=1 BOPL_RL_NO_RECORD=1 BOPL_QUIET_OVERFLOW=1
export BOPL_ROLLOUT_BF16=0 BOPL_TRAIN_BF16=0 BOPL_ENV_THREADS=10 OPENBLAS_NUM_THREADS=1
export BOPL_RL_GAME=$A/libbopl_sim.so BOPL_RL_BOOTSTRAP=$PWD/native/fixtures/movement.rep
run() {
    local name=$1 seed=$2
    shift 2
    if [[ ${RESUME:-0} == 1 && -f "$D/${name}_$seed/pool/state.json" ]]; then
        set -- "$@" --resume
    elif [[ -e "$D/${name}_$seed" || -e "$D/${name}_$seed.log" ]]; then
        echo "Refusing to overwrite ${name}_$seed" >&2; exit 1
    fi
    echo "$(date -Is) $name $seed"
    "$A/venv/bin/python" -u train/train.py --output "$D/${name}_$seed" --steps "${STEPS:-24576000}" \
        --seed "$seed" --learner-delay 0 --game "$BOPL_RL_GAME" \
        --workers 128 --buffers 4 --banks 4 --historical-every 2 --training-maps training-111 \
        --episode-ticks 10800 --loadout-pool all --loadout-kits native/data/lineups-human-mix.txt \
        --loadout-kits-share 0.30 --opponents self --pool-size 16 \
        --pfsp-f curriculum --pfsp-p 1.5 --pfsp-window 512 --snapshot-interval 10000000 \
        --opponent-timeout 15000000 --scripted-roster mixed-v2-easy,archer-v2-easy,pursuer-v2-easy,rusher-easy,rusher-medium,rusher-hard \
        --scripted-banks 2 --scripted-share-min 0.25 --scripted-share-max 0.90 \
        --scripted-elo mixed-v2-easy=120,archer-v2-easy=120,pursuer-v2-easy=120,rusher-easy=180,rusher-medium=280,rusher-hard=380 \
        --encoder v4 --hidden 512 --layers 1 --aim-fourier 4 --aim-ar 1 --v4-set-dim 128 \
        --v4-set-inner 64 --v4-flat-dim 256 --v4-ffn-dim 512 --v4-critic-dim 512 \
        --v4-critic-privileged 1 --v4-mean-pool 1 --v4-ablate 112 --v4-ent-attn 4 \
        --v4-pre-ffn-dim 512 --v4-critic-bins 21 --v4-belief-aux 1 --v4-geo-ext 1 \
        --v4-full-rows 0 --v4-row-budget 6,12,18,8 --optimizer muon-adamw --learning-rate 0.0004852184640654399 \
        --adam-lr 0.0003 --weight-decay 0.00015 --vf-coef 0.5 --horizon 128 --learner-passes 1 --minibatch-div 4 \
        --reward-kill 0.2883693237829292 --reward-timeout -1 --style styles/offense_kill_12_fast.toml \
        --style-fade-steps 1000000000000000000 --no-eval --no-in-run-rating --checkpoint-every "${CHECKPOINT_EVERY:-100000000}" \
        --entropy 0.008 --entropy-floor 0.001 --entropy-half-life 500000000 --entropy-head-scale 0.04,1.5,0.25 \
        --entropy-free-rows 1 "$@" >> "$D/${name}_$seed.log" 2>&1
}
if [[ ${BASH_SOURCE[0]} != "$0" ]]; then return; fi
for seed in ${SEEDS:-12401 12402}; do
    for arm in ${ARMS:-direct legacy slot}; do
        case "$arm" in
            direct) run direct "$seed" --single-slot-only 1 --renewable-hold ;;
            legacy) run legacy "$seed" ;;
            slot) run slot "$seed" --single-slot-only 1 ;;
            *) echo "Unknown arm: $arm" >&2; exit 1 ;;
        esac
    done
done
