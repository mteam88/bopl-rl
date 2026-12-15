# KB16 · Beam and Platform after the first Roll

**Keep the natural Roll and test Beam timing separately.** Removing Roll on one decision raised the number of starts with a later Beam or Platform activation by **4.00 ± 1.35 per 100 assigned starts** through tick 600. The [terminal score change](KB16_RESULTS.md) was −0.74 ± 1.25 percentage points. More activations did not establish better play.

[Secondary protocol](KB16_FOLLOW.md) frozen at fcab9934 after terminal results · [Counts and uncertainty](kb16_follow.json) · [Replay reader](kb16_follow.py)

## What happened after the edited decision?

On 927 of 2,976 paired starts the original policy activated Roll at the eligible combination. Count only events strictly after that decision. Of the 927 pairs, 538 had a later companion activation in both arms, 166 only with omission, 47 only with original play and 176 in neither. The 2,049 unchanged pairs contribute zero in every contrast. All differences below are omission minus original per 100 assigned starts. Widths are 1.96 paired standard errors across 124 map means.

| Through | Original with Beam or Platform | Omitted with Beam or Platform | Difference | Games ended, original → omitted |
|---|---:|---:|---:|---:|
| +3 decisions | 5 | 7 | +0.07 ± 0.23 | 0 → 0 |
| +15 | 331 | 350 | +0.64 ± 0.73 | 3 → 3 |
| +30 | 412 | 493 | +2.72 ± 0.96 | 104 → 37 |
| Tick 600 | 585 | 704 | +4.00 ± 1.35 | 278 → 175 |

By tick 600 the change was +3.49 ± 1.75 against DC and +4.50 ± 1.61 against R2 on 1,488 starts each. In [order 0–5](KB16_RESULTS.md) on 496 starts each it was +4.03 ± 2.20, +3.02 ± 2.67, +4.44 ± 2.51, +1.61 ± 1.66, +4.64 ± 2.88 and +6.25 ± 2.67. The fourth interval includes zero. Starts with jump originally on contributed +3.80 ± 1.33 and jump off +0.20 ± 0.29 on the full denominator. Jump was held fixed at the edit.

The very next activation was usually a delayed Roll after omission. Roll was first in 38 → 810, Beam in 446 → 49 and Platform in 122 → 18. No further entry before a terminal occurred in 168 → 10, while 153 → 40 remained live without another entry. No ambiguous first entries or unknown activations. Considering only the first companion, Beam came first in 453 → 536 and Platform in 132 → 168, with no ties. A subsequent Roll under original play repeats an ability already used at the intervention.

## Could this just be extra playing time?

**Post hoc check.** Compare each first companion window with the earlier of the two terminal ticks. Keep all assigned starts. Among the 166 gains, 119 came in windows completed by both games and 47 started after the original ended. Among the 47 losses, 37 came in windows completed by both and 10 started after the omission game ended. No discordant window straddled the earlier finish. The shared windows contributed +2.76 ± 1.06 and later windows +1.24 ± 0.69. Thus 82 of the 119 net gains occurred before either game ran out of time to respond. This split uses both futures and cannot identify what the bot should do. The JSON fields `exposure_*` count every first companion, while `only_*` restrict the numerator to a companion in one arm only.

## Did the bot have an opportunity to act?

Each column partitions all 927 edits by tick 600. The first row includes activations even when the timer was unready at the start of that four-tick window.

| Observation | Beam original | Beam omitted | Platform original | Platform omitted |
|---|---:|---:|---:|---:|
| Activated | 483 | 588 | 384 | 461 |
| Ready press, no activation | 102 | 151 | 70 | 134 |
| Ready, never pressed while ready | 103 | 167 | 117 | 194 |
| No ready window or activation | 239 | 21 | 356 | 138 |

Beam activation rose +3.53 ± 1.09 and Platform +2.59 ± 1.34. Any ready window increased 509 → 774 for Beam and 523 → 717 for Platform. Any ready press increased 405 → 605 and 406 → 523 respectively, unchanged by requiring full button legality. A press can occur after an activation. First entries with an unready pre-step timer numbered 180 → 134 for Beam and 48 → 72 for Platform.

The [native loop](../../../native/src/rollout/mod.rs#L12392) normally advances timers and checks entry outside an active ability. It advances timers before testing the strict threshold. The [tap](kb04.c) sees readiness before the whole four-tick interval. Roll can therefore postpone availability. A ready timer and a legal packet alone cannot establish castability. Trajectory, opponent responses and survival can also change. The [action persistence paper](https://proceedings.mlr.press/v119/metelli20a.html) and [Gymnasium implementation](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/wrappers/stateful_action.py#L148-L222) clarify why a single decision can cover multiple ticks. The [Faynt study](https://arxiv.org/abs/2610.02144) and [author release](https://x.com/coatol5/status/2110093868658205184) provide context for evaluating one policy across loadouts and disclosing delay. All measurements here use this offline simulator, D0 repeat four, with both policies reacting. No human evidence.

## Decision and reproduction

The secondary interval excludes zero with agreement across rivals. Prioritize [KB18](KB18.md). In [original KB16 play](kb18_support.json), 401 starts met the proposed Beam condition, DC 239 and R2 162, with 58/78/51/50/102/62 across the six orders. **395 of 401 had already requested Beam before it was ready.** All 401 sampled no ability at first readiness. Beam entered in 0 of the candidate windows, 49 through +3, 116 through +15 and 196 by tick 600. This motivates a retry timing test. The pilot's aim may still be unsuitable. Only fresh terminal results can support an intervention.

After KB16 verification run `test_kb16_follow.py`, `kb16_follow.py` and `kb18_support.py` in the CPU environment. A test fixture initially used the default slot order on rotated cases. Correcting its input made all five tests pass. Two independent raw reconstructions matched all 477 arm count pairs, changes and widths, including the post hoc split. The vectorized KB18 trigger and independent scalar checker agreed on all 2,976 starts. No new simulator games.

- [Follow-up report](kb16_follow.json) SHA-256 `fc75e61e763e61a492d8b4cf24a69697033ced86638c53e149036d4e2b3a3acf`
- [Trigger support](kb18_support.json) SHA-256 `b421126a97614ac46e4532d8f4c79aeb96a1d19445c76c9bf245c8ea858367e5`
