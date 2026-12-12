# O00 · is the order effect learnable across kits?

Retrospective feasibility study, not confirmation. Prior work already inspected both blocks (including Roll/Beam/Platform in a separate matched-order test). No data from R01, H01, F01 or live sessions. Fit once on `zero_ab` 12201, predict once on 12202. Don't choose a different fit after seeing validation. Decision rule for spending fresh games: order-score covariance positive on validation and estimated improvement ≥2 pp; otherwise favor other bets. No live or checkpoint changes.

- Fit the average outcome for the seat-0 **kit** across the two policy swaps and three D0 matchups on the same fixtures (base0 vs parent, base0 vs base9, shared0 vs base0). Exclude pairs requesting Random anywhere. Ridge linear probability model, centered at .5, one additive count per ability (penalty 10), plus per-position deviations centered across slots within each ability (penalty 100). Features = seat 0 minus seat 1. No tuning or label-dependent regularization. Select the highest-scoring distinct permutation using only own IDs, ties lexicographic. No changing the triple.
- Estimate the change to **142B** as B vs base0 in block 12202 using [Dudík et al.](https://arxiv.org/abs/1103.4601) style reward correction. For a logged order x and selected order z among k distinct permutations use `m(z) + k·1{x=z}·(y−m(x)) − y`; y = B's point, m = unclipped fitted matchup score including opposing kit for variance reduction only. Uniform with replacement makes order propensity 1/k given own multiset. Report replay matches, effective weight N and baseline, plus centered importance-only estimate `(k·1{x=z}−1)·(y−.5)`. Report covariance proxy `own_position_deviation(x)·(y−.5)` over all B legs. Average legs within pair, cluster by map with normal ±1.96 SE of centered cluster sums. Show SD-as-draw and deployment order on RBP descriptively. No other model selection.
- Approximate diagnostics only: pseudo-random initialization, correlated scheduling within an auto-refilled evaluation, no independence of the three fitted matchups, no resampling over training runs. Fitted and tested rivals differ. The selector may change real cast priority, not just network features. Only valid when order is ours to choose. Any gain needs fresh, whole responsive paired games on identical rival draws, both candidate seats, both at D0, against multiple opponents. No human claim.

## Result · do not advance this selector

[Reproduction record](pilot.json): 849 fit pairs, 863 validation pairs. On the 1,726 validation legs 142B scored 49.48%; 307 orders matched the selector (leg-weight ESS 292, **not** independent games). Estimated change +2.49 ±4.94 pp, centered importance-only +1.04 ±5.38 pp. Covariance −0.000248 ±0.000420 fails the sign gate. Treating late games as draws gives +4.11 ±3.83 pp but a negative covariance again. Don't select that sensitivity instead. The earlier large effect for one triple does not establish a learnable additive order rule; this noisy negative screen doesn't exclude other rules or effects. Independent audit regenerated all maps and kits and found no shared fixture seeds or unordered kit matchups; the blocks share maps, lineage and 142B. No new games spent.

```bash
export OPENBLAS_NUM_THREADS=1
P=native/artifacts/rl/venv/bin/python D=train/research/order
nice -n15 "$P" -B "$D/test_pilot.py" -v
nice -n15 "$P" -B "$D/pilot.py" | diff -u "$D/pilot.json" -
```
