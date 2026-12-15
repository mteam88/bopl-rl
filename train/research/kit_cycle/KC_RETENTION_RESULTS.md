# Other-kit performance depended on the training run and evaluation panel

**The loss on kits sharing no target abilities did not repeat across the two comparisons.** On the [KC15](KC15_RESULTS.md) panel, the mixed policy fell 4.58 ± 2.32 points behind ordinary training on these kits. The aggregate loss of 1.97 ± 1.78 just cleared the two-point retention rule. On [KC13](KC13_RESULTS.md), mixed led by 1.44 ± 2.34 on the same category. The [secondary rule](KC_RETENTION.md) for changing rehearsal failed. Leave the original decisions intact.

## Mixed minus matched ordinary RL

Each cell shows percentage points ±1.96 paired standard errors over 124 maps. Each world contributes both seats. None and any refer to the six abilities in the two target kits. The gap subtracts the any margin from the none margin, accounting for covariance across maps.

| Panel and rival | Starts per actor, none / any | None | Any | Gap |
|---|---:|---:|---:|---:|
| KC13 both | 2,298 / 1,670 | +1.44 ± 2.34 | −0.45 ± 2.63 | +1.89 ± 3.52 |
| DC01 broad 13137 | 1,166 / 818 | +1.72 ± 3.19 | −0.24 ± 4.26 | +1.96 ± 5.32 |
| K2 | 1,132 / 852 | +1.15 ± 3.56 | −0.65 ± 3.15 | +1.79 ± 4.83 |
| KC15 both | 2,226 / 1,742 | −4.58 ± 2.32 | +1.38 ± 2.61 | −5.96 ± 3.45 |
| DC01 broad 13137 | 1,140 / 844 | −5.09 ± 3.14 | +2.25 ± 4.19 | −7.34 ± 5.38 |
| K2 | 1,086 / 898 | −4.05 ± 3.34 | +0.56 ± 3.14 | −4.61 ± 4.57 |

When the exclusion also covers all Brawl abilities, mixed led ordinary by 1.52 ± 2.93 on KC13 (1,314 starts) and trailed by 3.58 ± 2.98 on KC15 (1,284 starts). The corresponding gaps were +1.31 ± 3.70 and −2.39 ± 3.76. Both include zero.

## What the loss means

Mixed still scored above the founder by point estimate on the six-ability exclusion, +3.05 ± 2.42 in KC13 and +1.19 ± 2.36 in KC15. Falling behind ordinary could reflect how much ordinary learned. The data do not establish forgetting. Against its own founder midpoint the corresponding margins were +2.33 ± 2.62 and −0.58 ± 2.48. Replaying the same KS07 mixed and midpoint weights on KC15 gave −1.71 ± 2.22 on 2,226 starts. That shift with fixed weights illustrates the uncertainty from changing worlds alone. No comparison isolates seed effects.

The mixed assignments contain all 35 abilities but only 26, 30 and 25 distinct pilot abilities in the three positions. Ordinary contains 35 in each. [KB17](KB17.md) will hold the kit and world fixed and rotate all three abilities from positions present in mixed practice to positions absent there. This is a fresh stress test. Neither group is a representative sample of all other kits.

## Verification

Frozen in 31694529 after aggregate results. On CPU run `kc_retention.py kc13 T P R S` and `kc_retention.py kc15 T P R S` with the respective result receipts. Both full-panel checkers passed. An independent reconstruction checked all 2,464 batch hashes and matched all 192 estimates and widths within 1e−11 points. Each panel has 1,984 other-kit worlds. Both pooled groups cover every map. Rival subsets can omit maps, retained as zeros in the variance calculation. The uncertainty conditions on these policies and simulator rivals. No human evidence.

- [KC13 groups](kc13_retention.json) SHA-256 `0ef2885c6fc1d780edb1a9bef72f48aa5d195871e6c48ddb3bda3f848a409295`
- [KC15 groups](kc15_retention.json) SHA-256 `3cc0342cd291fa7bba16c0738bcff44ba758c8326c8c4f07feb1e7f9981c8399`

Repeat the same calculation with `kc_retention.py kc16 T P R S` only after the [KC16](KC16.md) closure checks and independent review. Keep its qualification rules unchanged.
