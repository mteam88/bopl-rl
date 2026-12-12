#!/usr/bin/env bash
# From repo root. Safe to invoke again after interruption, not for changed recipes.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source train/research/renewable.sh "$PWD/native/artifacts/rl/horizon01"
exec 9>"$A/research-gpu.lock"
flock -n 9 || { echo 'Research GPU already reserved' >&2; exit 1; }
STEPS=983040000 CHECKPOINT_EVERY=245760000 RESUME=1
P=$A/venv/bin/python
export BOPL_RL_LOG_DIR=$D/logs
mkdir -p "$BOPL_RL_LOG_DIR"
if [[ ! -e $D/train.sha256 ]]; then
    sha256sum train/research/{renewable.sh,horizon/run.sh} train/{*.py,bopl.ini} \
        "$PYTHONPATH"/pufferlib/_C*.so "$BOPL_RL_GAME" native/data/lineups-human-mix.txt \
        styles/offense_kill_12_fast.toml > "$D/train.sha256.tmp"
    mv "$D/train.sha256.tmp" "$D/train.sha256"
fi
for seed in 12631 12632; do
    arms=(legacy direct long directlong)
    if [[ $seed == 12632 ]]; then arms=(directlong long direct legacy); fi
    for arm in "${arms[@]}"; do
        dir=$D/${arm}_$seed
        [[ ! -e $D/PAUSE ]] || exit 0
        sha256sum --quiet -c "$D/train.sha256"
        (( $(df -Pk "$D" | awk 'END{print $4}') > 20971520 )) || { echo 'Low disk' >&2; exit 1; }
        if [[ -f $dir/status.json ]] && "$P" -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(not (s["status"]=="complete" and s["learner_steps"]==int(sys.argv[2])))' "$dir/status.json" "$STEPS"; then
            echo "Already complete: $dir"; continue
        fi
        (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) > 7600 )) || { echo 'GPU occupied' >&2; exit 1; }
        gamma=.995; controls=()
        if [[ $arm == *long ]]; then gamma=.9995; fi
        if [[ $arm == direct* ]]; then controls=(--single-slot-only 1 --renewable-hold); fi
        run "$arm" "$seed" --gamma "$gamma" "${controls[@]}" --ema-decay .9999 \
            --prio-beta-fix 1 --anneal-lr-fix 1 --metrics-every 2457600
        "$P" -c 'import json,sys; s=json.load(open(sys.argv[1])); assert s["status"]=="complete" and s["learner_steps"]==int(sys.argv[2]),s' "$dir/status.json" "$STEPS"
    done
done
[[ ! -e $D/PAUSE ]] || exit 0
"$P" -u train/research/horizon/panel.py "$D"
