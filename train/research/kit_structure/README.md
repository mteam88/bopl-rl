# What does repeating a kit test? · 2026-12-12

**A balanced list of 210 triples mostly repeats exact kits, not pairs.** In the archived simulator matches, individual ability IDs carried most of the predictive signal. Adding within-kit pairs improved forecasts a little. The sample cannot resolve whether exact triples matter: most test kits had at most two appearances in the fit data. None of these observations shows that changing practice frequencies improves a policy.

## Historical prediction check

Fit on 5,922 worlds (26,024 games) with mixed historical delays. Score on 1,440 other worlds (8,640 games) where **both policies evaluated at zero delay**; not all policies trained at zero. The splits share maps and related policies, but no world seeds. These are previously inspected development data, **not** a blind test, a measure of human ability, or a new RL run.

| Add to the model above | Ordinary score | Games ≥6,960 ticks scored as draws |
|---|---:|---:|
| Ability ID counts vs predicting 0.5 | +371.395 ± 42.982 | +102.498 ± 25.091 |
| ID by slot | +1.308 ± 5.341 | +2.731 ± 3.401 |
| Unordered pairs within each seat | +9.529 ± 3.696 | +3.193 ± 2.245 |
| Unordered triple within each seat | +0.198 ± 0.337 | −0.153 ± 0.226 |

Entries are **reductions in mean squared prediction error ×10,000**, not win-rate points. Each row refits the model with one additional block. The target is seat 0's mean score (win 1, draw ½, loss 0); positive means better prediction. The late-as-draw column changes the fit and test labels alike. It does not infer intent to stall.

- **Support:** of 2,880 test-seat kits, 437 never appeared in fit and 2,083 appeared at most twice, counting unordered triples before differencing seats. The median test triple appeared twice, the median constituent pair 60 times (range 38–83). A weak triple result is not evidence against triple-specific strategies. A weak slot increment doesn't rule out bad slot choices by either bot.
- **Sensitivity:** permitting repeated IDs within a seat gives 7,089 fit and 1,712 test worlds; pair gains +11.677 ± 3.673 ordinary and +4.735 ± 2.221 late-as-draw. With distinct IDs, adding broad controls for how many strong abilities each kit has *before* adding pairs leaves +5.872 ± 3.493 and +2.893 ± 2.221. These controls use the three sorted ID logits per kit and their squares, estimated on fit worlds for ordinary score, late-as-draw score and their difference plus ½. The residual need not be a learned combo; the game mechanics alone could produce it.
- **Authored-list check:** in the zero-delay test split, 498 worlds differed between seats in how many constituent pairs belonged to the [21 authored kits](../../../native/data/lineups-human-mix.txt) (49 unique pairs). Adjusting for ID by slot gives **+0.621 ± 2.083 percentage points** of seat score per extra authored pair. The exact-kit indicator gives +11.023 ± 16.113 pp on only 11 imbalanced worlds. Separate descriptive OLS fits on all test worlds with intercept, seat differences and map-clustered errors; membership is not randomized exposure, nor do these logs establish the full training history.

### Method and uncertainty

[Probe](probe.py) uses a fixed allowlist of 20 JSONL files from the [142B investigation](../../../native/artifacts/rl/investigate_142b/report.md) and [zero-delay study](../../../docs/ZERO_DELAY.md). [Report](report.json) records paths, SHA-256, line counts, splits, versions, and all estimates. In the [evaluation layout](../../../eval/gpu_eval.py), the same ordered kits stay with physical seats while policies swap. Verify both legs and corresponding matchups, then average all games sharing `(seed, map, six slots)` **once per world**. Each test world contributes six games, not six independent observations. Exclude requests for Random (ID 1; realized ID absent). Main analysis also excludes a repeated ID within either seat; overlap across seats is allowed.

Fractional logistic regression uses seat 0 minus seat 1 feature counts, no intercept, no cross-seat interactions, summed log loss plus ½ λ times squared coefficients. Exploratory λ: ID 3, slot×ID 60, pair 90, triple 90, sorted controls 1. Report includes λ = 10, 30, 90, 300 for the added pair or triple block with earlier penalties fixed. Pair gains depend on shrinkage; at λ=10 the distinct-ID late-as-draw estimate is negative and noisy. No multiple-comparison correction. The ± numbers are approximate 95% normal half-widths: sum centered loss differences divided by world count (or OLS coefficient influences) within map, then 1.96 × √124 × sample SD of those map sums. They condition on fitted weights and historical checkpoints; they **do not** quantify across-training uncertainty.

## A more discriminating practice test (not run)

For this calculation only, assume 35 concrete IDs, 70% uniform triples **without replacement within each kit**, 30% uniform from 210 distinct triples, randomized order, before scripted pins. This is not the [historical sampler](../kit_audit/README.md). A particular pair occurs in 3/595 uniform kits. If it appears in `c` curated rows, its overall frequency relative to uniform is `0.7 + 0.3 × 595 × c / 630`. Every selected triple gets `0.7 + 0.3 × 6545 / 210 = 10.05×`.

- **Balanced:** 560 of 595 pairs occur in one row (0.983× overall), 35 in two (1.267×). This tests concentration on exact triples, not generally increased pair exposure.
- **Concentrated:** take `(0, 2, z)` for `z ∈ {5, 6, 9, 10, 13, 14}` and all 35 cyclic translations modulo 35. This gives 35 anchor pairs `(i, i+2 mod 35)` in six rows each (2.4× overall versus 0.983× in balanced), 420 pairs in one and 140 in none. The probe checks that the two lists are disjoint, have 210 triples each and use each ID 18 times. Both sets of bases are in the report.

Pair training seeds across arms, with a common random relabeling of IDs per seed and disjoint worker streams across seeds. Keep the zero-delay interface, opponents, reward and budget matched. Freeze evaluation before training: measure anchor pairs with third IDs **off both curated lists** (not necessarily unseen in broad practice), against common opponents and matched maps, orders and seats; guard broad performance, displaced pairs, and late games. A gain only on listed triples would not demonstrate transfer. The [sampler](../../bopl_puffer.h) draws one branch per duel, so changing the list can also change rival exposure. This tests an allocation package, not a single causal component. Replicate across training seeds, not just evaluation fixtures.

## Reproduce from the repository root

Requires the archived local files in `report.json`; no simulator, new games, accelerator, or network needed. The check compares versions, byte identities and estimates rounded to three decimals. Omit `--check` to print the full JSON for comparison across environments.

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n15 taskset -c 10 native/artifacts/rl/venv/bin/python -B train/research/kit_structure/probe.py --check
```
