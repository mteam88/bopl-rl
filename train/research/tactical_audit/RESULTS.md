# T01 · independent audit of the 24-tick loss veto

**The veto earned independent replication, not promotion.** Ranking the alternatives improved whole-game score by **4.31 percentage points over raw play** and **2.44 points over random selection**. This controller forks the simulator, including hidden state and future RNG. It is not a deployable single-seat policy or a human benchmark.

All arms used the 142B EMA at D0, repeat four. R played its raw sample. When a 24-tick forecast against a neutral opponent predicted a loss and at least one alternative did not lose, T selected the highest-scoring of three alternatives; U chose uniformly among all three, including losing options. T and U shared the tie-breaking order, not necessarily the same later decisions. The real opponent reacted normally.

| Arm | W / L / D | Score | Timeouts | Sudden death | Mean ticks |
|---|---:|---:|---:|---:|---:|
| R · raw | 883 / 1,015 / 86 | 46.67% | 38 | 720 | 4,038 |
| T · ranked | 962 / 923 / 99 | 50.98% | 41 | 757 | 4,258 |
| U · random | 918 / 976 / 90 | 48.54% | 41 | 731 | 4,159 |

| Paired score difference (pp) | Pooled [95% interval] | Generalist | Stress | Seat 1 / 2 |
|---|---:|---:|---:|---:|
| T − R | +4.31 [2.62, 6.02] | +3.43 | +5.19 | +3.68 / +4.94 |
| T − U | +2.44 [1.36, 3.58] | +2.97 | +1.92 | +2.07 / +2.82 |
| U − R | +1.86 [0.33, 3.40] | +0.45 | +3.28 | +1.61 / +2.12 |

Both pooled lower bounds passed the [fixed sequence](../tactical/PLAN.md), T − R then T − U. Other contrasts are descriptive. Both T − R track estimates were positive. T played 220 more ticks on average, but the gain remained **+4.13 pp** treating sudden death or ≥6,960 ticks as draws. These two indicators coincided in every game, so this is one sensitivity check in practice. Timeouts rose **0.15 pp**, below the 1 pp limit. T overrode 2,171 of 2,112,873 decisions in 835 games; 761 overrides had tied alternatives. Writer overflow occurred in 32 R, 33 T and 34 U games; none were removed.

## Reconstruction

Independently checked the sealed ledger against the pinned schedule: 124 maps × four deals × two tracks × two seats = 1,984 matched trios (5,952 games). Checked ordered kits, endpoints, decision counts and recorded choices against the permutation tapes. Scored candidate wins/draws/losses as 2/1/0 half-points, assigning timeouts and equal win flags one half-point. Summed paired differences by map, then directly indexed the map totals with 20,000 resamples of 124 maps with replacement (PCG64 seed 82470999; linear 2.5th and 97.5th percentiles). Intervals condition on these fixed agents and deals, not independent training seeds, unseen opponents or human players.

Every arm aggregate, score and secondary contrast, interval and gate field matched the [verified report](report.json) exactly. The embedded receipt matched the seal; latency sample counts were checked, not the percentiles, since individual timings are not in the ledger. No scorer import or game replay.

| Artifact | SHA-256 |
|---|---|
| `inputs.json` / pin | `efbb88f2a558e5ccb8c02bde374ee943cae9b643fd463f5388b57485adef870d` |
| `games.jsonl` | `6dbcb11657af7d4dc2095c4f796312dd08194fc778b405d2641df4fec10f7a8d` |
| `receipt.json` | `fb99d45232a0741b113bf76dcbeb26ba21bb2765b459f6ade830b9bf3c289c87` |
| `report.json` | `bd9b652baf9a36cf35823136e7e5fb0af8613bb90396f0efff5e57900b7f695e` |
