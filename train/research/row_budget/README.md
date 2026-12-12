# Does v4 packed-row overflow materially change the policy?

**Decision (2026-12-12):** yes on affected states, not established as a major source of lost strength. Leave pinned trials untouched. Before the next matched cohort, test `--v4-full-rows 1` with the existing `--v4-row-budget 6,12,18,8`, confirm batched rollout, and measure peak VRAM and steps/s. This is a correctness check, not evidence that full rows will improve win rate.

## What actually happened

The two completed `renew_ab/direct_*` pilots logged one learner forward per update (`train/train.py:1863–1879,2047`, `train/bopl_v4.cu:1985,2422–2440`). This is the **last** minibatch, not all four. Each logged minibatch contains 48 recurrent segments × 128 decisions. Denominators count sampled slots, not unique states.

| Pilot | Logged overflow forwards | Dropped entity rows | Largest excess | Lower bound on affected decisions / 6,144,000 |
|---|---:|---:|---:|---:|
| 12401 | 23 / 1,000 | 128,223 | 14,573 | 2,684 |
| 12402 | 10 / 1,000 | 28,560 | 7,988 | 600 |

The lower bound sums `ceil(excess / 48)` over logged overflows. We do not have these exact states or unlogged minibatch counts.

- The cap is **global per set per minibatch**. In `train/bopl_v4.cu:124–191,1443–1457,1609–1620,1899–1910`, valid rows (column zero nonzero) are packed in sampled segment order, then time order. For entities, the cap is 6,144 × 18 = 110,592. An observation with 48 entities can retain all of them. When capacity runs out, at most one observation loses part of its set; subsequent observations lose the entire set. Caching does not change the scan.
- Batched rollout (`train/bopl_rollout_v4.cu:277–304,499–529`; pilot `direct_12401.log:13–15`) and evaluation (`train/bopl_v4_eval.h:265–317`, `eval/gpu_eval.py:256–292`) use all layout-valid rows. This is separate from the observation writer's nearest-48 selection (`train/bopl_obs_v4.h:274–291,373–375`).
- Pooling/attention and backprop respect the clamped total (`train/bopl_v4.cu:438,536,645–676,824–833,1024,1069`). A fully cut set contributes zeros and no direct entity-path gradient for that step; the other inputs, recurrent state, policy and critic still train. The denominator of the PPO ratio comes from rollout, its numerator from the learner. Even with unchanged weights these are different inputs. A ratio outside [0.8, 1.2] **does not** always zero the gradient; the advantage sign matters (`train/pufferlib-bopl.patch:3228–3240,3856–3884`).
- Priority sampling is with replacement. Duplicates on opposite sides of the cutoff can give different predictions. `index_copy` uses one block per sampled index without resolving duplicate destinations when refreshing ratios and values (`train/pufferlib-bopl.patch:3578–3622,3640–3659,4011–4026`). This creates a potential conflicting-write issue for subsequent minibatches. Its frequency and GPU consequences **were not measured**.

## Frozen CPU counterfactuals

`probe.py` samples fresh zero-delay self-play using the pilots' final checkpoints (32.768M physical, 24.576M learner decisions), training maps and per-seat kit marginals, no historical opponents; unlike the trainer the 30% authored branch is sampled independently for each seat. Each pool contains 6,144 player decisions in 48 segments. Mean entities per decision were 15.10 and 13.65: neither pool naturally overflowed. We compare full vs cut observations at fixed weights, masks, initial memory and reset flags, propagating memory changes within a segment. Joint distributions enumerate all button choices and conditional aims; these pilots have one legal hold. These are CPU sensitivity tests, not CUDA parity tests or independent experiments.

**Historical excess replay:** for each logged excess E, permute the same pilot's fresh segments and drop E valid rows from the packed suffix. This reproduces the number and ordering rule of lost rows, not the original minibatch or state distribution. Affected steps count instances from the first cut through segment end. Prefix and no-cut checks matched bitwise on 1,538 / 968 decoder rows respectively.

| Pilot | Affected steps (partial cuts) | Mean joint TV | Mean KL(full‖cut), nats | Mean absolute value shift | Full-policy mass outside ratio bounds | Same mass averaged over all logged slots, proxy |
|---|---:|---:|---:|---:|---:|---:|
| 12401 | 8,702 (20) | .196 | .165 | .0749 | 63.23% | .0896% |
| 12402 | 2,232 (10) | .217 | .205 | .0808 | 69.36% | .0252% |

The last column is a scale illustration, not an observed PPO clipping rate. Correlated resampling and a single final checkpoint per pilot preclude significance claims.

**Exact-cap stress:** put the same segment first and last and oversample each pool's densest segment until the real 110,592 limit is reached before the last segment. All 128 decisions of the duplicate were compared. This demonstrates order dependence under the actual cap; the constructed batches are not prevalence estimates.

| Pilot | Distinct segments / 48 | Total entities | Excess | Mean joint TV, first vs last | Mean absolute value shift |
|---|---:|---:|---:|---:|---:|
| 12401 | 36 | 115,964 | 5,372 | .258 | .0641 |
| 12402 | 9 | 112,878 | 2,286 | .311 | .0870 |

## Next test and falsifier

With `--v4-full-rows 1`, `set_overflow` counts rows **kept** above the nominal budget. `set_cut` counts per-example cuts only for explicit `P,S,E,L` limits. In-budget GEMM granules are unchanged (`train/bopl_v4.cu:1640–1655,1997–2026`). At D128/I64/4 attention heads, the extra training activations are estimated at `6144 × (12 × 792 + 30 × 2152 + 24 × 760)` bytes ≈ 541 MiB per allocation (`:1910–1964`), not a measured VRAM peak. The per-bank rollout fallback registers `full=false` (`:1932–1940`); if that path is needed, test maximum nominal budgets `6,24,48,32` instead, noting different granularities.

Instrument every minibatch, recording affected steps and duplicate-index disagreements before refresh. On a saved overflow batch, freeze weights, masks and initial memory and permute segment order. Compare budgeted vs full vs independent reference logits and values. The excess tail discrepancy should vanish under full rows; under-budget results should stay unchanged up to numerical precision. If not, investigate another mismatch. Do not prioritize this as a strength lever without substantial real exposure or a replicated held-out gain at matched compute.

Reproduce from repo root with the existing `native/artifacts/rl` venv, simulator, pilot checkpoints, sidecars and metrics (checkpoint hashes and RNG seeds in `result.jsonl`):

```sh
set -o pipefail
nice -n15 native/artifacts/rl/venv/bin/python -B train/research/row_budget/probe.py | diff -u train/research/row_budget/result.jsonl -
```
