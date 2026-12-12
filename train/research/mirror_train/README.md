# Mx01 — training only

Question: at fixed compute, does matching both players' **ordered** kits on half of resets help a mature generalist? This is a continuation, not a new policy design or a test of human strength. No ratings, endpoint selection, or evaluation happen here.

- Both arms load the exact 142B FP32 parent with fresh Muon/AdamW state, using `response.run.common_args()` unchanged. The parent sidecar declares D9 (not a verified lifetime training record); the learner and **every** frozen bank now act at D0. The native D9 fallback is intentionally overridden; encoded bank delay `1` means zero ticks. Recheck the live bank table at reset and every rollout.
- All 111 training maps; three draws with replacement from all 35 concrete abilities per kit. Ordinary samples independent kits. Mirror sets `--mirror-share .5`, copying seat 0's kit to seat 1 in order on selected resets. No authored kit mix, scripts, teachers, league swaps, or EMA. Four empty bank-kit tables enable introspection without pinning any kits.
- 128 workers, 4 buffers, horizon 128. Half the games run current vs current (two learner rows), half current vs frozen parent (one learner row). Thus 16,384 of 24,576 learner decisions per update are self-play; the other 8,192 span four equal banks. Not a claim about the fraction of **completed** matches.
- Full order: ordinary → mirror at 14017, mirror → ordinary at 14273. Each of the four endpoints is the last raw checkpoint after 16,000 updates: 393,216,000 learner decisions, 524,288,000 physical player decisions, 917,504,000 padded rows. The canary uses seed 14529 and only 100 updates (2,457,600 learner decisions) per arm with the same schedule. Never use the canary for scoring.

## Offline checks from the repository root

Use the [repaired exposure binding](../exposure/README.md) under `exposure01-fp32-build/dependency`, not the older readback-only binding. Both ordinary and mirror require batched FP32 rollout GEMMs and shared streams (BOPL_GPU_SPLIT=0). The [allocation repair](../response_debug/impact.md) changes the build receipt and invalidates the old study pin. Keep device stages blocked until the repaired build and its D01 prerequisite are reviewed and the study is re-frozen.

```sh
py=native/artifacts/rl/venv/bin/python
mx=train/research/mirror_train/trial.py
pin=df7f9cec62f0dd22eed5e389f50f4c9bb7a1249cffa62115d20e339c7dc51637
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
nice -n19 taskset -c 5,6 "$py" -B -m unittest discover -s train/research/mirror_train -v
nice -n19 taskset -c 5,6 "$py" -B "$mx" check  # compare only with a reviewed post-repair pin
```

`check` resolves all six configurations in the pinned private build without allocating a GPU. The CPU tests compare 98,304 native sampler draws against replay and exercise the Python trainer loop, progress checks and receipt against synthetic rollouts and mocked weights. They do **not** validate actual GPU routing or training. Never substitute a newly printed pin for the precommitted one after drift.

## Future, explicit GPU stages only

Do not queue or auto-chain these. Each stage needs its own release decision. First require D01's closed gate and an idle local GPU. With the variables above:

```sh
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 "$py" -B "$mx" canary --pin "$pin"
```

After completion, validate on CPU: `"$py" -B "$mx" verify-canary --pin "$pin"`. This stage rechecks the packed-aim bank-route diagnostic, or runs it once if its directory is absent. The diagnostic tests a bank-3 perturbation against controls, not every packed row. Inspect the canary before deciding on full training.

```sh
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 "$py" -B "$mx" run --pin "$pin"
```

After completion, validate on CPU: `"$py" -B "$mx" verify --pin "$pin"`. `trial.verify(pin)` returns `{arm_seed: record}` including absolute `path` and the `endpoint` weight/metadata hashes. Use only `native/artifacts/rl/mirror01/{arm}_{seed}/train/checkpoints/policy-524288000.bin`. The separate canary root is `native/artifacts/rl/mirror01-canary`.

Both launch commands use the shared nonblocking `research-gpu.lock`, preflight free space and device occupancy, and stop on `native/artifacts/rl/PAUSE` or a stage-specific PAUSE, alarming logs, invalid clocks or metrics, a 600 s stall, or wall limits (360 s per canary arm, 7,200 s per full arm; 1 h / 9 h group limits). No adoption, overwrite, resume or automatic retry of partial groups. Quarantine failures for investigation.

## Exposure evidence and limits

Each job records per-worker absolute reset counts, map, side, six actual slot IDs and active bank in `deals.bin` at reset and every rollout boundary. The verifier replays the native random streams and requires exact agreement at each sampled boundary, plus agreement with native completed-game counts by map and historical bank. The receipt separates forced copies from accidental equality. **Intra-rollout deals are reconstructed**, not observed; forced learner decisions have bounds, not exact timing. A shared training seed pairs starting streams, not subsequent worlds: the mirror branch consumes a mixture draw and skips three draws on copies. Two seed pairs do not provide a precise estimate of between-run variance.
