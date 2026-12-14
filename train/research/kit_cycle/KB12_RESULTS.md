# KB12 · The Dash activation repeated. The score gain disappeared.

**Do not force a Meteor release.** In Meteor / Dash / Rock, releasing only Meteor made the Dash slot activate immediately in 186 of 194 eligible openings, up from zero. But the [registered primary](KB12.md) was final score across all 1,488 assigned starts. That changed **−0.47 ± 1.14 percentage points**. Both rival estimates were negative. The positive lower bound and both rival requirements failed. Keep [KB11](KB11_RESULTS.md) separate and close this intervention without a retry or a training reward.

## Fresh games

Three panels covered 744 shared worlds, two orders and both seats. KS06 mixed faced DC01 broad 12881 and R2. Both actors reacted throughout at D0 repeat four. At the first qualifying contest the actor naturally activated Meteor alone. On its next eligible simultaneous request for Meteor and Dash, release cleared only the Meteor bit. Aim, jump, other buttons, hold, recurrent transition and the opponent packet were held fixed at that decision. This test used privileged simulator counters. It cannot establish human performance.

| Order | Starts | Edits | Dash, base → release | Rock, base → release | Score, points | Through 600 | Late as draw |
|---|---:|---:|---:|---:|---:|---:|---:|
| Meteor / Dash / Rock | 1,488 | 194 | 0 → 186 | 0 → 0 | −0.47 ± 1.14 | −0.87 ± 0.68 | −0.60 ± 1.02 |
| Same vs DC | 744 | 109 | 0 → 105 | 0 → 0 | −0.40 ± 1.81 | −1.14 ± 1.03 | −0.60 ± 1.64 |
| Same vs R2 | 744 | 85 | 0 → 81 | 0 → 0 | −0.54 ± 1.12 | −0.60 ± 0.80 | −0.60 ± 1.04 |
| Meteor / Rock / Dash | 1,488 | 256 | 3 → 99 | 3 → 144 | −0.84 ± 1.22 | −1.31 ± 0.74 | −0.91 ± 1.20 |
| Same vs DC | 744 | 153 | 3 → 49 | 2 → 93 | −0.87 ± 1.85 | −1.61 ± 1.15 | −0.94 ± 1.83 |
| Same vs R2 | 744 | 103 | 0 → 50 | 1 → 51 | −0.81 ± 1.58 | −1.01 ± 0.91 | −0.87 ± 1.47 |
| Both orders | 2,976 | 450 | 3 → 285 | 3 → 144 | −0.66 ± 0.82 | −1.09 ± 0.52 | −0.76 ± 0.74 |

All effects are release minus base with 1.96 paired map standard errors. The three panels share 124 maps and one pilot. Wins score one, draws half. The early column neutralizes games still live after tick 600. The last column recodes finishes from tick 6,960 as draws. The within-map difference in terminal effects, Dash second minus Rock second, was +0.37 ± 1.70 points. These data do not establish that one order benefits more from the edit.

In the primary order, W/L/D went from 1,004/475/9 to 997/482/9. Of the 194 edits, 27 improved the outcome, 34 worsened it and 133 tied. With Rock second, W/L/D went from 1,102/383/3 to 1,090/396/2, with 33 improved, 45 worse and 178 tied. No games timed out. All 2,526 unedited pairs reproduced exactly. Overall effects by rival were −0.64 ± 1.27 against DC and −0.67 ± 0.95 against R2. Seat 0 changed −0.54 ± 1.05 and seat 1 changed −0.77 ± 1.17, with 1,488 starts per seat and per rival.

## Which slot fired?

Dash gains and losses were 186/0 with Dash second and 96/0 with Rock second. Each count covers the edited window of up to four ticks. The two rows for each order partition its score and activation changes, always dividing by the full 1,488 starts. The original request for Rock defines the split.

| Second slot | Requested Rock | Edits | Dash contribution | Rock contribution | Terminal contribution |
|---|---|---:|---:|---:|---:|
| Dash | Yes | 149 | +9.74 ± 2.12 | 0 | −0.34 ± 1.00 |
| Dash | No | 45 | +2.76 ± 0.95 | 0 | −0.13 ± 0.56 |
| Rock | Yes | 151 | 0 | +9.48 ± 2.20 | −1.41 ± 0.95 |
| Rock | No | 105 | +6.45 ± 1.62 | 0 | +0.57 ± 0.76 |

When both buttons remained pressed, extra activations went to the earlier slot. The negative score contribution with Rock second and requested resembles KB11. This comparison cannot isolate what Rock caused. The game states and opportunities differ, and the pooled event counters cannot resolve movement success. The evidence supports tracking requested buttons and actual activations separately in future skill tests.

## Verification

Release 0ae0f8a8, bopl-kb12 invocation `843cdb862a5f49fe9c067847bb04ede2`, Dec 14 2026 16:46:00–17:41:10 ET, zero restarts. After external sealing, `kb12.py verify P C` replayed the native packets and `check_kb12.py P C` reconstructed the results. A separate CPU reader matched the 24 tapes, all eligible edits and prefixes, assignments, counts and 68 paired estimates within 1e-12. [All 11 groups](kb12_report.json) include W/L/D, timing, both rivals, seats and all request contributions.

- P `4185598c2fe849451e42968a8ad2594cd3cba719c626b777fb892c9b229eefed`
- Physical plan SHA-256 `850195b9947640cd5ef6745ca94f67a0b693e36184ca0c0b1d16a34f52ffb08e`
- C `e474aee04e4fbaae27a48fa6568c3cb113128930f02af85c9209572d9fcfca11`
- Report SHA-256 `bc86d71ad75d58a81790c85e7203d13fae7d5f9d896581b5a1f00002331cc5c6`
