# Mx01 reset RNG challenge

**Verdict: OK for a comparison of training recipes, not a paired-world causal test.** No gross map, role, worker or ability imbalance found in this prefix. This is a synthetic sampler check, not evidence of learning, outcomes, or the fraction of learner steps spent in forced mirrors. Use `mirror_train/deals.py:audit` with real counters for those exposure bounds.

`draw.c` calls `bopl_draw_config` from the trainer header, recreating worker initialization from `train/binding.c` and `bopl_puffer.h` without starting the simulator or loading policies. Training-111, 35 concrete IDs with replacement, no authored kits, empty bank kit tables, no scripts or pins; even worker = self, odd worker = bank `(i / 2) % 4`. Each seed and arm gets 128 × 4,096 setups. All 2,097,152 emitted maps, seats and ordered kits agree with `mirror_train/deals.py:stream`. The branch indicator is reconstructed from each C world seed and checked against that replay. Across 256 distinct seed-worker initializations, no setup stream enters another's prefix through 36,864 calls (invertible xorshift; distinct starts and no start reached again). This does not apply between arms with identical initializations.

- Seed 14017: 262,148 forced (131,125 self; 131,023 bank), six accidental ordered matches in treatment and ten in control. Seed 14273: 262,371 forced (131,266 self; 131,105 bank), nine accidental in treatment and twelve in control. Denominators per seed: 524,288 treatment, 524,288 control, half in each role.
- Across seeds, forced shares by bank × learner seat range 49.71–50.58%, by map 48.08–52.22%, by worker 47.83–52.39%, by player 0 slot × ID 48.72–51.16%. Empirical control vs treatment total variation is at most 0.00831 by map and 0.00454 by individual player-slot. `max_abs_z` is a descriptive scale for deviations from 0.5, not an independent-trials test. Multiple strata, deterministic streams and only two training seeds preclude that interpretation.
- Control consumes eight words per setup. Treatment consumes six when forced and nine otherwise. Only 287 and 326 worlds match by worker and setup ordinal; 66,090 and 65,817 are shared at *any* ordinal. At every shared world, treatment player 0's kit is control's last two player 0 slots followed by player 1's first slot. Equal seeds do not pair episodes.
- Seat is on a separate linear xorshift stream, identical across arms by worker and setup ordinal. Because worker initialization XORs in the same seed difference, at each ordinal **all** 64 bank workers either flip seats across seeds (2,017 ordinals) or all match (2,079). This is not a claim about synchronized wall-clock play.
- `native/src/random.rs` warms the same xorshift once from the world seed. In `native/src/rollout/mod.rs`, the first authored ground's intro delay uses the map word for a width-one integer, then the treatment mixture word (control: player 0 slot 0) for the fraction. The branch is therefore recoverable from the raw word; modulo 1,000,000 disperses it over thousands of narrow bands. Across 18 equal raw-word bins, forced shares range 49.28–50.58%; these are *not* exact engine ticks. Coarse balance cannot exclude a hidden dependency.

For a confirmation isolating copying, keep both ordinary kit draws regardless of branch, use a separately domain-separated mixture draw keyed by seed, worker and episode ordinal, and overwrite only the second kit on copies. Independently mix seat seeds too. Replicate across fresh training seeds and evaluate policies on frozen matched fixtures; do not treat sampled resets as independent training replicates.

From repository root:

```sh
set -o pipefail
D=train/research/mirror_draw
taskset -c 8 nice -n15 timeout 120 env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 native/artifacts/rl/venv/bin/python -B "$D/check.py" | diff -u "$D/report.json" -
```
