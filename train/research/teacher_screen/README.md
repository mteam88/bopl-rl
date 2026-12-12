# W4 · Does the pilot add value on its own kits?

Structured **simulator development** screen, not a live-equivalence, holdout or human benchmark. No training or policy selection here. The [motivation](../next_trial/TEACHERS.md) is to separate an exploiter's policy advantage from kit strength.

* Each family (Close Brawl, Magnet Pull) has four ordered W4 kits in [pins.json](pins.json); each occurs 60 times as learner in its embedded 240 training lineups. On every kit, A is the W4 specialist, its exact S3 EMA initialization, then 142B EMA. B is always 142B EMA. All four original checkpoints trained with delay 9; both seats **override to zero**. No weight surgery. Rust `BOPL_RL_FORM_BODY=1` (not historical client parity), ability spawns off, FP32, temperatures 1, repeat 4, 240 neutral warmup, stocks 0, cap 10,800 ticks. Legacy actions, writer 112.
* Each family-kit has a distinct base `393210000 + 1000 * (4 * family_index + kit_index)`; indices start at zero in the order above. Use the evaluator's shuffled 124 maps, both seats, keeping kits with policies. Draw B's concrete triple independently with replacement (IDs 2–38 except 12 and 15) per pair with NumPy `default_rng(base ^ 0x573401)`. Repeat identical map, seed, kits, sampler streams and slot assignments across all three pilots. One full batch of 248 slots per pilot-kit, no refills. **24 batches × 248 = 5,952 games**. Sampling and world states can diverge after actions differ.
* Score A 1/½/0 including all draws. Report W/L/D, timeout counts, ≥6,960-tick late proxy and sensitivity treating late games as draws. For each specialist minus each control average both seats and four kits within map, pair by **map ID**, then report mean of 124 differences ± `NormalDist().inv_cdf(1-.05/(2*4)) * sd(differences)/sqrt(124)`. Approximate simultaneous 95% intervals across four contrasts, conditional on fixed policies and these scenarios. One draw per map-kit, no independent training replication. Per-kit scores and sensitivity measures descriptive only.
* A family qualifies for a separate teaching experiment only if **both** lower bounds are positive. A bound spanning zero is inconclusive; if neither qualifies, skip direct imitation for now. No claim about whether the student can learn it, unseen opponents, generalist strength or human performance.

From repo root, CPU-only checks (no simulated games):

```sh
P=native/artifacts/rl/venv/bin/python D=train/research/teacher_screen
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' nice -n15 "$P" -B "$D/screen.py" check
CUDA_VISIBLE_DEVICES='' nice -n15 "$P" -B "$D/test_screen.py" -v
```

Only in a separately reserved idle local GPU window: `CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 nice -n15 "$P" -B "$D/run.py" --run`. Takes `research-gpu.lock` nonblocking; refuses an occupied device, ≤7,600 MiB free GPU, ≤20 GiB free disk or existing `native/artifacts/rl/teacher_screen01`. One hour hard wall cap. A `PAUSE` file in that output directory stops before the next batch. No partial credit, overwriting or automatic retries. The runner checks returned delays, counts, hashes and task order; the receipt appears only after all batches pass. Recompute from raw game rows, not evaluator summaries: `CUDA_VISIBLE_DEVICES='' "$P" -B "$D/screen.py" score`. `manifest` prints the input and schedule fingerprint for inspection; don't refresh pins after play. Receipts guard against accidental drift, not malicious rewrites.
