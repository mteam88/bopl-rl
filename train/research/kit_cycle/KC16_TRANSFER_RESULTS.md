# KC16 · Higher rates helped mainly against the two exact counters

**The rate increase gained 4.28 ± 2.06 points on the two exact counter matchups and lost 0.34 ± 1.21 on held-out random defenders.** The paired difference was +4.62 ± 2.25 points, DC +6.03 ± 3.04 and K2 +3.21 ± 3.05. The direction held for both Roll (+4.03 ± 3.04) and Bow (+5.21 ± 3.21). This [post hoc comparison](KC16_TRANSFER.md) uses the same games as the [original decision](KC16_RESULTS.md), which stays unchanged.

## Does specialization still help?

Yes against ordinary RL and the specialist weight merge on this panel. Removing the exact counters leaves uncertain gains over the two most recent mixed policies. Each entry is the higher-rate policy minus the named reference, in percentage points. Shift is the change from removing counters. DC and K2 columns use the reduced panel.

| Reference | Original | Without counters | Shift | DC | K2 |
|---|---:|---:|---:|---:|---:|
| Same seed, original rates | +0.14 ± 0.82 | −0.63 ± 0.90 | −0.77 ± 0.38 | −0.44 ± 1.28 | −0.83 ± 1.26 |
| Matched ordinary | +4.53 ± 0.99 | +3.13 ± 1.07 | −1.40 ± 0.44 | +4.27 ± 1.57 | +1.99 ± 1.48 |
| KC05 | +8.34 ± 1.07 | +7.12 ± 1.14 | −1.22 ± 0.48 | +9.05 ± 1.63 | +5.19 ± 1.57 |
| KC08 student | +4.78 ± 0.90 | +4.00 ± 0.92 | −0.79 ± 0.40 | +4.89 ± 1.51 | +3.10 ± 1.24 |
| KS06 specialist merge | +4.16 ± 1.00 | +3.16 ± 1.04 | −1.00 ± 0.45 | +4.39 ± 1.43 | +1.93 ± 1.55 |
| Own founder midpoint | +2.25 ± 0.89 | +1.28 ± 0.93 | −0.97 ± 0.43 | +1.33 ± 1.32 | +1.23 ± 1.28 |
| KS07 mixed | +0.90 ± 0.85 | +0.44 ± 0.92 | −0.45 ± 0.39 | +0.80 ± 1.45 | +0.09 ± 1.16 |
| KS08 mixed | +0.97 ± 0.82 | +0.26 ± 0.93 | −0.71 ± 0.36 | −0.10 ± 1.49 | +0.62 ± 1.14 |

For comparison, the original-rate control led its own founder midpoint by 2.69 ± 0.99 without the counters. Its shift was −0.31 ± 0.44. No counterfactual here measures the effect of removing these matchups from training. The defenders, abilities and matchup difficulty also change.

## Checks

Per actor the original overall comparison had 15,872 starts. The reduced comparison keeps 4,464 starts each on Roll and Bow, all six rotations and both seats, plus all 3,968 other starts. Each family retains one third of the weight. The omitted 2,976 starts made up one sixth of the original weight. Each rival has half the starts. Brawl checks stay separate.

[Specification](KC16_TRANSFER.md) frozen 1ed46e86 after seeing the family means. Run [kc16_transfer.py](kc16_transfer.py) on CPU with T P R S from [KC16](KC16_RESULTS.md#verification-and-next-test). The synthetic fixture caught incorrect centering of rival-specific widths when combining strata. Each rival sees a given exact counter on only 62 maps. Center the original overall score directly on all 124 maps, then subtract its map residuals from those of the reduced score. Three tests passed. Independent raw reconstruction checked 1,232 hashes and 158,720 rows from ten actors and matched 42 counts and 405 estimates with widths. Widths use 1.96 paired map standard errors conditional on these policies. One training seed, two offline simulator rivals. No human inference.

[Full results](kc16_transfer.json) SHA-256 `427bc3e7c09035b72996914cdbf28f6ea07e9fb807e70f05e53e8f9ac6240f45`.
