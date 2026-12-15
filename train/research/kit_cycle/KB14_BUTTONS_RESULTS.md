# KB14 · The previous button combination changes whether Roll continues

The bot used its own recent button history to decide whether to keep pressing Roll. On the 2,875 starts where [KB14](KB14_RESULTS.md) forced Roll alone, showing that Beam and Platform had also been pressed raised the next Roll request probability from **31.47% to 69.29%**. The paired difference was **+37.82 ± 4.60 percentage points**. Neither other timer was ready at the original press in any of these starts. Both rivals showed the effect.

This [exploratory query](KB14_BUTTONS.md) changed four observation values at decision 32, the two other ability bits from decision 31 and their matching one-decision run lengths. Incoming memory, aim, jump, Roll, the game state and all other inputs stayed fixed. The alternative inputs were never used to play a game. The actual single-bit intervention still failed by −7.02 ± 3.22 points across all 2,976 assigned pairs. It remains rejected.

## The same query on naturally chosen starts

On the 50 starts where the bot chose Roll itself, it always pressed another ability too, again with neither other timer ready. Clearing those other bits and runs reduced the mean next Roll probability from **90.89% to 69.19%**. The observed combination minus neither gave +21.70 ± 18.37 points. This is a small, selected sample spanning 20 maps, and the DC estimate includes zero. Even with both other bits set, the edited openings had a lower mean than the natural ones. The populations differ in the original decisions, jump, movement, aim and history.

All 2,925 starts had a live next decision with all buttons legal. Below, neither and both refer to Beam and Platform in the most recent input. Roll stays pressed in every query. The observed column uses the original combination. Draws count actual Roll requests in the recording. Probabilities are percentages. Differences are percentage points with ±1.96 paired standard errors clustered across 124 maps, approximate with sparse support.

| Starts | Rival | n / maps | Draws | Observed | Neither | Both | Both − neither | Observed − neither |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Edited | Both | 2,875 / 124 | 911 | 31.47 | 31.47 | 69.29 | +37.82 ± 4.60 | 0 |
| Edited | DC | 1,431 / 123 | 411 | 28.69 | 28.69 | 65.00 | +36.31 ± 4.89 | 0 |
| Edited | R2 | 1,444 / 124 | 500 | 34.22 | 34.22 | 73.54 | +39.32 ± 5.42 | 0 |
| Natural | Both | 50 / 20 | 45 | 90.89 | 69.19 | 91.81 | +22.62 ± 18.54 | +21.70 ± 18.37 |
| Natural | DC | 28 / 12 | 25 | 90.88 | 73.45 | 92.52 | +19.07 ± 23.50 | +17.43 ± 22.97 |
| Natural | R2 | 22 / 14 | 20 | 90.91 | 63.77 | 90.91 | +27.13 ± 20.98 | +27.13 ± 20.98 |

Each single-button contrast starts with neither extra button. The interaction is the joint change minus the two individual changes. On edited starts both extra inputs mattered and the interaction included zero. The results do not establish that either button has a larger effect.

| Starts | Rival | Beam only | Platform only | Interaction |
|---|---|---:|---:|---:|
| Edited | Both | +18.42 ± 2.83 | +17.90 ± 3.06 | +1.50 ± 3.67 |
| Edited | DC | +17.20 ± 3.18 | +16.34 ± 3.41 | +2.77 ± 4.24 |
| Edited | R2 | +19.64 ± 3.55 | +19.44 ± 4.01 | +0.25 ± 4.81 |
| Natural | Both | +16.66 ± 14.36 | +7.70 ± 8.91 | −1.74 ± 8.87 |
| Natural | DC | +10.03 ± 12.47 | +5.46 ± 7.66 | +3.58 ± 6.96 |
| Natural | R2 | +25.10 ± 20.41 | +10.56 ± 15.98 | −8.52 ± 17.00 |

## Decision

A separate post hoc recount of all 24 archives found that jump timing differed sharply. Among 2,875 edited starts, 1,043 went from jump off to on at decisions 31–32. Of these, 881 kept requesting Roll for at least two decisions and **zero** for four. Those 881 account for 881/911 of all edited two-decision runs. Among 50 natural starts, 44 had jump pressed at both decisions and 43 of those 44 kept Roll for four. Only 9 edited starts had jump pressed at both decisions, with 7 lasting four. Jump at decision 32 occurs after the edit, so this breakdown cannot establish cancellation or isolate a duration effect.

Test the extra presses when the bot already chose Roll in [fresh KB15 games](KB15.md). Preserve its original start time, jump, aim and hold. Count actual activations, uninterrupted requests and new jump presses separately. A new jump can end the charge. Pressing Roll again is distinct from completing a dash. The primary question remains final score. These artificial histories cannot show that adding buttons, changing duration or starting earlier improves play.

[De Haan et al.](https://arxiv.org/abs/1905.11979) study misleading predictive cues in imitation learning and test them using interventions. [Chen et al.](https://arxiv.org/abs/2106.01345) condition action predictions on prior actions in a [different sequence model](https://github.com/kzl/decision-transformer/blob/master/gym/decision_transformer/models/decision_transformer.py#L60-L100) (blob f76f8f3b8f91794b322fc7012d1be65476857d06). The [Faynt announcement](https://x.com/coatol5/status/2110093868658205184) describes a shared checkpoint in another game. These provide context only. The local measurement concerns the frozen KS07 mixed actor in the offline simulator.

## Reproduction

Plan 5f6e7ff4, implementation 90183987. Four synthetic tests passed. The guarded CPU replay matched all 24 prefixes, 196,374 live pilot packets, the sampled recurrent update at 31 across arms, decision 32 history, logits and memory, and the observed cells of the four queries. Independent reconstruction matched all 54 estimates and widths within 3 × 10⁻¹⁴ points. An independent native replay of R2 order 4 reproduced all 980 probabilities exactly across 15 natural and 230 edited starts.

Under the [KB14 CPU rules](KB14.md) run [kb14_buttons.py](kb14_buttons.py) with `replay /tmp/FRESH/replay`, independently hash complete.json as H after successful exit, then use `score /tmp/FRESH/replay H`. The reader pins P, C and S from the [verified primary](KB14_RESULTS.md). It checks the source and all query hashes. The [full report](kb14_buttons.json) includes unrounded values and widths.

- Source SHA-256 `782a0e3a8a1a806f0ab9abded497e0f07db94b8a44407900b6f7cece595e9b6d`
- H `36fa0eff93ecb762b3157cc4624f14b53922ae181d715daa0a35d1ac3889baf6`
- Report SHA-256 `c319b5a0259a19588c63bbfd1617419843c483d6556fb5208debaa69b871d78e`
