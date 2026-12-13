# Spawn visibility: Linux q32 vs training f64, 142B at D0

**Two first packets differed in 393 archived development starts. Both were one
step of directional aim (360/255 ≈ 1.412°) on level 122.** No neutral/directional,
button, hold or legal-mask changes. One flip in 366 zero-stock starts, one in
27 two-stock starts. These are paired simulator observations, **not** Unity
agreement, gameplay results or evidence of strength against humans.

## What changed

- All 393 state wires and sets of player coordinates differed. Per-start maximum
  absolute x/y gap across the two players: median 33, max 338,690 raw Q32.32
  units (max ≈ 0.000079 world units).
- Excluding the 48 privileged entries, 359/393 observation rows differed
  numerically. Median six changed entries; median largest absolute change
  7.45e-9, worst 1. Each of the three heads' logits differed on 242/393 starts.
  All 393 q32 repeat controls matched exactly, including observation, mask,
  logits and decision. This does not test repeated f64 calls independently.
- **Level 122 stood out before tracing.** In a post hoc scan, all five
  starts on that level, and none of the other 388 starts, had an entity-feature
  gap >0.001. In every one of the five, at least one q32 entity row was ≥0.0359
  away from every f64 row in max absolute feature distance, even permitting row
  reuse. Reordering cannot remove the difference. That scan alone does not isolate a causal feature. Three starts had slime gaps >0.001;
  no other observation block crossed that threshold.
- For each head we also estimate the fraction of a continuous shared uniform
  that would select **different** categories, using the two masked softmax CDFs
  in index order. This is not total variation (TV), nor a second set of sampled
  trials. Aim is conditional on the actual common sampled buttons, not integrated
  over alternative combinations. Mean aim disagreement under this coupling was
  0.1892%, max 23.15% (max TV 3.32%). Level 122 contributed 0.7335 of 0.7436
  summed aim disagreement, or 98.6%. Tiny tails can round away in double CDFs.
  Two realized flips on these particular seeds are not a population estimate.

## Scope and checks

`measure.py` uses the pinned first 559 journal lines only, selecting every
2-player entry: 393 distinct replay hashes, 120 maps, 393 distinct map/world-seed
pairs, 255 distinct journal sampler seeds. The decoder checks file checksum and
format; the script checks the journal digest, per-replay hash, header/seat/kit
consistency, duration, and 240 neutral inputs on both seats. No winner, score or
post-warmup behavior enters the calculation. It never steps beyond warmup.

For each installed Rust simulator the reset at tick 240 is cross-checked by
manually stepping 240 neutral ticks from zero and matching the serialized state
after normalizing only warmup and episode clocks on the check copy. The shim sees
only the unmodified native reset. World seed and stocks come from replay metadata;
`FORM_BODY=0`, periodic ability spawns off, no search. Offline Rust source identity
checking is off; exact installed binaries are hashed, not rebuilt. The two builds
are not a controlled compiler/precision ablation. Neither is a Unity reference.

P2, legacy 142B EMA FP32 writer 112, temporary copy with only the two config delay
fields changed from nine to zero. Reset the same shim for q32, f64, then q32;
independently check buttons → AR aim → hold sampling with SplitMix64 seeded by
`7 * journal_seed + 1` and the returned masks/logits. The shim's internal stocks
config stays at its default zero even when the simulator has two. This does not
attempt to match the historical checkpoint, controller, sampler implementation
or archived first action. Repeat four and zero configured delay are asserted;
a first decision cannot establish later cadence, state age, input application,
latency, drift over trajectories, or outcome impact.

`report.json` contains aggregate counts and hashes only. For numeric metrics
`changed` counts nonzero values; `n` is the applicable subset (e.g. only actual
directional flips for degrees). The entity threshold and continuous-uniform
analysis are exploratory. Two complete final runs matched byte-for-byte.

## Post hoc: can the platform explain both first decisions?

**Yes, in the actor-input test.** All five level-122 starts have the same
trajectory for entity 14 (asteroid, hierarchy 136) in each simulator: one
geometry, not five independent physics replications. At tick 240 training
minus q32 position is (+3.478, +1.444) world units, velocity (+0.801, +0.331).
`intervene.py` takes every subset of x, y, vx, vy from one wire, substitutes
it in a copy of the other, resets the actor and repeats in both directions.
No edited state is stepped. In [swaps.json](swaps.json), an empty suffix is
the untouched base; the other simulator is the donor.

- All four fields together reproduce the donor decision on all five starts
  in either direction. Maximum entity-feature gap falls from 1 to 1.86e−9;
  summed shared-uniform aim gap falls from 0.73347 to 3.13e−6 (q32 base)
  or 1.49e−5 (training base). No mask or sampled button/hold changes.
- No single field flips either sampled decision on the q32 base. In reverse,
  y alone restores both decisions but leaves a summed gap of 0.52446. Sampled
  equality is not distributional equality. These artificial inputs are a
  sensitivity diagnostic, not necessarily reachable states.

### A one-branch explanation from authored geometry

`orbit.py` compares neutral tick 181–240 trajectories to a separate 2D
point-body calculation. The [authored](../../../native/data/rollout.json)
first waypoint is −16,384 Q32.32 units from the center in x (−2⁻¹⁸ world
units), with zero y offset. The three-second delay expires on update 181:
180 × 71,582,788 is 48 raw units short. In `native/src/vector.rs`,
`normalized_safe` preserves the input if the squared magnitude vanishes.
The [fixed multiply](../../../native/src/fixed_q32.rs) shifts each squared
component by 32 bits before adding, so this nonzero vector remains tiny.
The training float instead normalizes to (−1, 0). The first exported x
velocity at tick 182 is −16,063 raw in q32 vs −4,210,752,235 in training,
exactly predicted. The first position across the waypoint plane is at ticks
195 and 182 respectively. Of 22 nonempty authored orbits across 124 levels,
only two initial offsets meet this underflow test; both are on level 122.
The other starts at update 271, outside this trace. This is not a survey of
later motion, contacts or other normalizations.

The float calculation includes the lagged AnimateVelocity spring, orbit force
and integration, not collisions. It matches **every** exported training motion
component across all 60 sampled states. Preserving the tiny vector instead of
normalizing when the rounded nonzero input underflows (updates 181–195) changes
the crossing to 195. Maximum errors vs q32 in x, y, vx, vy are 38, 32, 32, 20
raw units, respectively. Substituting just that prediction at tick 240 into
the training wire, **without copying q32 motion**, restores both sampled aim
changes, 5/5 matching q32 and summed aim gap 1.49e−5 ([orbit.json](orbit.json)).

This is not a patched Rust run. Test an orbit-only branch in an isolated build
against paired unpatched controls, including the other maps and later orbit,
before changing any future training defaults. The model is trace-specific:
test exact zero, nonzero float vectors rounding to zero, and half ties before
any port (Python rounds ties to even, Rust float export away from zero).
Independent arithmetic reconstruction reproduced all three trajectory hashes;
its discrete shared-draw check agreed on 5,000 synthetic pairs. No change to frozen studies.

## Reproduce from repository root

Use an idle CPU 7 with no inherited `BOPL*` settings. The script checks affinity,
priority, thread count, CPU time, PAUSE markers and input hashes, and requires
`-B` and assertions. Tests use synthetic data but import the same pin checks.

```bash
set -eo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 NVIDIA_TF32_OVERRIDE=0
D=train/research/spawn_visibility
run() { taskset -c 7 nice -n19 native/artifacts/rl/venv/bin/python -B "$@"; }
run -m unittest discover -s "$D" -v
run "$D/measure.py" | diff -u "$D/report.json" -
run "$D/intervene.py" | diff -u "$D/swaps.json" -
run "$D/orbit.py" | diff -u "$D/orbit.json" -
```
