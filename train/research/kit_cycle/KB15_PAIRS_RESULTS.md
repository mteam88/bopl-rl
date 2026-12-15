# KB15 · The current observation accounts for most of the matched Roll difference

With identical recent button inputs, the bot was **38.32 ± 16.38 percentage points** more likely to keep requesting Roll in the starts where it had originally pressed jump. The average contribution from exchanging incoming memory was **−0.88 ± 6.45 points**. Exchanging three displayed aim directions contributed +4.76 ± 3.62. The remaining observation contributed **+34.45 ± 10.68**.

These are comparisons of the frozen KS07 mixed actor on [closed KB15 games](KB15_RESULTS.md). They do not estimate the effect of pressing jump. They also do not imply the policy ignores memory. [Memory updates precede sampling](../../../eval/gpu_eval.py#L296-L333) at the initial Roll request. Earlier history and the state at initiation can affect that memory. The current state and the most recent aim can already reflect the sampled action.

[Matched design](KB15_PAIRS.md) · [All eight probabilities, contributions and counts](kb15_pairs.json) · [Timing design](KB15_TIMING.md) · [Timing estimates](kb15_timing.json) · [Observation blocks](KB15_BLOCKS.md)

## Who was compared

Among 898 eligible starts, 227 could be paired across original jump settings within map and ability order. Using all combinations gave 154 pairs from 79 map and order combinations on 42 maps. The other 671 starts have no match. The earlier [63.23 ± 9.49 point comparison](KB15_HISTORY_RESULTS.md) used all 898 with one weight per start. Here a start can enter several pairs. The change in estimate does not measure the effect of matching alone.

In all queries the actor sees two previous decisions with no buttons, then jump and Roll alone with one-decision runs. The eight combinations vary the three displayed aim directions, remaining observation and incoming memory between the members. For each input we averaged its incremental change over the six replacement orders. All changes go from the originally jump-off member to the jump-on member. The outcome is the probability of requesting Roll again one decision later.

| Pairs | n / maps | Off → on, % | Gap | Aim | Current observation outside action history | Memory |
|---|---:|---:|---:|---:|---:|---:|
| All | 154 / 42 | 10.36 → 48.68 | +38.32 ± 16.38 | +4.76 ± 3.62 | +34.45 ± 10.68 | −0.88 ± 6.45 |
| Same rival | 45 / 26 | 11.12 → 42.12 | +31.01 ± 23.83 | +3.40 ± 3.01 | +27.76 ± 16.20 | −0.15 ± 8.70 |
| Both DC | 20 / 14 | 5.04 → 41.99 | +36.95 ± 27.44 | +2.35 ± 2.74 | +30.61 ± 18.18 | +3.99 ± 10.82 |
| Both R2 | 25 / 17 | 15.98 → 42.23 | +26.25 ± 31.41 | +4.25 ± 4.12 | +25.47 ± 24.87 | −3.47 ± 8.36 |

Exchanging just the memory on the off member's observation gave −6.34 ± 6.00 points. On the on member's observation it gave +4.53 ± 10.28. The attribution averages across backgrounds including mixed ones. It can hide opposing responses. Current observation contributions were positive by point estimate in all six orders, with 21, 33, 22, 13, 39 and 26 pairs respectively. See the full report for uncertainty by order.

## Timing and seat differences

Only 50 pairs shared the same seat. All 45 same-rival pairs shared a world and differed in seat. The remaining 109 crossed rivals and world seeds. Jump-on starts initiated Roll an average of 4.05 ± 3.19 decisions earlier. Only 11 pairs shared an initiation time, including two against the same rival.

| Jump-on initiation | n / maps | Decisions on minus off | Gap | Current observation | Memory |
|---|---:|---:|---:|---:|---:|
| Earlier | 84 / 34 | −11.79 ± 2.51 | +49.02 ± 17.10 | +41.50 ± 12.69 | +0.79 ± 5.27 |
| Same time | 11 / 8 | 0 | +29.87 ± 36.07 | +42.79 ± 31.97 | −13.17 ± 16.55 |
| Later | 59 / 20 | +6.22 ± 1.19 | +24.67 ± 25.37 | +22.85 ± 15.64 | −0.97 ± 10.94 |

Widths are 1.96 paired standard errors clustered across 124 maps, approximate for sparse groups. The studies reuse recordings. Hybrid observations can be physically inconsistent. The equal-time group gives little precision. No artificial input entered a game. The original stripping decision stands, with no new evidence on terminal score, completed dashes or human performance.

## Verification

Plan 74e8f5b5, implementation 4993ca27, timing plan 6e5e02ee. Four synthetic tests passed. The KB15 checker and base replay matched 181,100 live pilot packets across 12 prefixes, original inputs, logits, memory, legal button masks and the earlier endpoint probabilities. A separate reconstruction matched all pair identities, counts and 140 estimates and widths within 2.9 × 10⁻¹⁴ points. A second native replay regenerated both seats against both rivals in order 4 and agreed on 312 probabilities within 1.2 × 10⁻¹⁶. All 20 timing estimates and widths matched a separate calculation within 10⁻¹².

Use the [KB15 CPU rules](KB15.md#release) with the earlier [history directory](KB15_HISTORY_RESULTS.md#checks-and-reproduction) H_DIR. Run [kb15_pairs.py](kb15_pairs.py) with `replay H_DIR /tmp/FRESH/pairs`, externally hash its complete.json as E after clean exit, then run with `score H_DIR /tmp/FRESH/pairs E`. Use [kb15_timing.py](kb15_timing.py) with `H_DIR /tmp/FRESH/pairs E` after independent review.

- E `ea42feda5e99fbdf0d4142fa66a869dffeb3968a762cd9bd27c64fd66d77fcc3`
- Pair report `6ade9c46283c6e0d23771f2da17a9eb1b6e8942af581992f4ed954c7ccb26d21`
- Timing report `f88613f63877e10e905f65e9225a46abf3abefa26a31fbbf08760d5723eb0e68`

[Taufeeque et al.](https://arxiv.org/abs/2506.10138) and their [Sokoban code](https://github.com/AlignmentResearch/learned-planner/blob/25d97ccf1030b60e41efc98de985542bfea791f8/learned_planner/learned_search/activation_patching.py#L1-L5) study internal activations in a different recurrent policy. [Zhang and Nanda](https://arxiv.org/abs/2309.16042) discuss sensitivity to how interventions are defined. The [Faynt paper](https://arxiv.org/abs/2610.02144) and [author announcement](https://x.com/coatol5/status/2110093868658205184) describe a shared checkpoint in another game. These sources do not identify a local tactic.
