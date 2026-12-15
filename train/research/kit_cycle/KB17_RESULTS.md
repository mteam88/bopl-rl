# KB17 · No clear evidence that missing slot practice caused the retention gap

**Keep the current rehearsal assignment.** Across 7,936 fresh simulator games, rotating a held-out kit into positions absent from mixed practice changed the mixed minus ordinary score margin by **−1.51 ± 3.35 percentage points**. Both training pairs had negative estimates, but the upper bound was positive and R2 favored the rotation. The [registered rule](KB17.md) required a negative upper bound and a negative result against both rivals. The interval still allows a consequential loss.

[Full results by pilot, training pair, rival, seat and block](kb17_report.json)

## What changed on the same starts?

Each pilot played 992 matched starts per order condition across 248 unfamiliar triples, two rivals and both seats. The two orders placed all three abilities in slots present in the mixed training table or all three in slots missing from it. Opposing kits, maps, world seeds and sampling streams stayed fixed within each comparison. One native actor per seat, both reacting, D0 repeat four. Scores count draws as half. Widths use 1.96 paired standard errors over 124 maps, conditional on these policies.

| Pilot | Supported W/L/D | Score | Missing W/L/D | Score | Change in points | Timeouts included in draws |
|---|---:|---:|---:|---:|---:|---:|
| KS07 mixed | 503/454/35 | 52.47% | 532/430/30 | 55.14% | +2.67 ± 3.58 | 11 → 5 |
| KS07 ordinary | 499/452/41 | 52.37% | 547/407/38 | 57.06% | +4.69 ± 3.76 | 10 → 8 |
| KS08 mixed | 530/426/36 | 55.24% | 529/436/27 | 54.69% | −0.55 ± 3.38 | 10 → 5 |
| KS08 ordinary | 523/440/29 | 54.18% | 520/428/44 | 54.64% | +0.45 ± 3.43 | 7 → 11 |

| Group | Mixed minus ordinary, supported | Missing | Change in margin | Through 600 contribution | From 6,960 as draws |
|---|---:|---:|---:|---:|---:|
| KS07 | +0.10 ± 3.04 | −1.92 ± 3.28 | −2.02 ± 4.62 | −0.05 ± 1.99 | −1.01 ± 3.71 |
| KS08 | +1.06 ± 3.32 | +0.05 ± 3.28 | −1.01 ± 4.77 | −0.60 ± 1.78 | −0.35 ± 3.30 |
| Mean | +0.58 ± 2.27 | −0.93 ± 2.41 | −1.51 ± 3.35 | −0.33 ± 1.27 | −0.68 ± 2.47 |
| DC | +2.12 ± 3.30 | −2.82 ± 3.53 | −4.94 ± 5.14 | +0.50 ± 1.82 | −1.81 ± 3.98 |
| R2 | −0.96 ± 3.33 | +0.96 ± 3.46 | +1.92 ± 4.53 | −1.16 ± 1.59 | +0.45 ± 3.00 |

The missing order also reduced the summed slot frequencies in ordinary practice for 201/248 kits. The founder had prior experience and only 18 of 24 eligible abilities appear in the selected triples. The experiment measures a change in play under rotation. Inferring an effect of training coverage itself would require changing the training assignment.

## How often did the same buttons resolve differently?

The [secondary check](KB17_OPENINGS.md) was specified after seeing terminal results, before reading the opening events. Compare first activations through tick 600, identifying the ability in its new slot. Each column below counts 992 paired starts. A first event with multiple active slots or mismatched controller IDs in either arm makes the pair ambiguous.

| First activation | KS07 mixed | KS07 ordinary | KS08 mixed | KS08 ordinary |
|---|---:|---:|---:|---:|
| Same ability | 480 | 412 | 457 | 413 |
| Different abilities | 144 | 146 | 131 | 160 |
| Only in supported order | 56 | 61 | 67 | 51 |
| Only in missing order | 43 | 67 | 58 | 66 |
| Neither order | 213 | 224 | 225 | 230 |
| Ambiguous | 56 | 82 | 54 | 72 |

Across 3,968 paired comparisons on the four pilots, 581 changed identified ability. Only **72** showed the same set of at least two pressed, timer-ready abilities with the lowest such slot firing in both orders. Of those 72, 67 had all the same abilities pressed and 18 activated at the same decision. The mixed minus ordinary difference for this pattern was −0.50 ± 0.86 per 100 assigned starts. Across the 581 changes, 126 had identical sets of pressed abilities and just 58 happened at the same decision. Most changes involved a different request, and trajectories could already have diverged.

In supported order the lowest pressed ready slot activated in 1,260/1,505 first windows with at least two such slots, versus 1,022/1,407 in missing order. The [native loop](../../../native/src/rollout/mod.rs#L12407) advances timers before scanning, while the [tap](kb04.c) reads readiness before four ticks. Additional cast restrictions and multiple bodies matter. The counts cannot establish that the earliest button overrode a better play.

The same identified ability opened both games more often for mixed than ordinary, 937/1,984 versus 825/1,984, +5.65 ± 2.62 per 100 assigned. DC gave +4.03 ± 3.61 and R2 +7.26 ± 3.24. This exploratory contrast includes differences in how often an entry could be identified. The difference in **different** identified abilities was only −1.56 ± 1.98, with ambiguity also lower for mixed by 2.22 ± 1.58. Consistency by itself need not improve score.

## Late finishes and rival differences

Post hoc, averaging the two training pairs, rotation changed mixed score by +1.06 ± 2.44 and ordinary by +2.57 ± 2.64 points. The paired DC minus R2 difference between their changes in margin was −6.85 ± 6.99. Finishes before tick 6,960 contributed −2.27 ± 5.02 and later finishes −4.59 ± 4.87. These use all assigned starts with draws centered at zero. The difference remains uncertain and the rival panels also differ in writer, world seeds and opposing kits. [All secondary counts and estimates](kb17_openings.json) include late finish incidence for each order and pilot.

[Procgen](https://arxiv.org/abs/1912.01588) and its [implementation](https://github.com/openai/procgen/blob/master/procgen/env.py#L66-L88) motivate controlling which environments are held out. Here the holdout concerns pilot triples. The [Faynt paper](https://arxiv.org/abs/2610.02144) and [author announcement](https://x.com/coatol5/status/2110093868658205184) describe one policy playing multiple characters elsewhere. Unequal delays in some of their matchups further limit comparisons. No evidence here concerns human strength.

## Verification

Dec 15 2026, 07:18:28–08:56:49 ET, release da874272, invocation `e4ef463951d0408fae6fa2adb1c5e8d8`. Native replay and the independent [registered checks](KB17.md#release) passed. A separate raw reconstruction matched 285,696 assignment bytes, all 32 archives, 133 paired estimates and widths, 56 outcome cells and the decision. Five synthetic tests of [the secondary reader](test_kb17_openings.py) and a separate raw reconstruction of 441 additional estimates and widths passed. Run [kb17_openings.py](kb17_openings.py) in the artifact CPU environment after the registered checks. No new games or action edits.

- P `d693ec609dab947666985bf58ccb483426f0b3f86dac01660f6445ef1bb3fc90`
- C `9196bcb4f6db1cdf21e4cbe146aeb43de267e600b1daa529f489914fafc2791f`
- Report `3aa20086daf40a762511fd8790594fa259de7b55862a6f569bef802cab7c4c16`
- Secondary `75ff318050e278a5d000a1b17d22aee26c8b7bef6763bd0255ef34359f34f185`
