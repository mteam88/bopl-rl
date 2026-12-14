# KB11 · Releasing Meteor changed which ability fired

With Meteor / Dash / Rock, the original bot kept pressing Meteor and Dash together in 80 eligible openings. **Dash fired immediately in 0 of 80. Releasing just Meteor made it fire in 78 of 80.** That is **+15.73 ± 3.74 percentage points** across all 496 assigned starts. The [registered activation test](KB11.md) passed against both rivals. The difference persisted through 60 ticks.

The full-game score across all six orders changed **−0.20 ± 0.55 points**. Keep the original actor. In secondary comparisons the two Meteor-first orders gave opposite estimates. The encouraging one depends on 29 changed outcomes. [KB12](KB12.md) tests it on fresh starts.

## What changed

The [previous experiment](KB10_RESULTS.md) changed the first decision. Aim and button changes at the next decision left several possible explanations. KB11 left the opening untouched. After a sole Meteor activation on the first eligible contest, the experiment cleared the Meteor button once on the very next simultaneous Meteor and Dash request. Aim, jump, Rock, Dash, hold, sampled recurrent transition and rival input stayed fixed at the edit. Both policies then reacted freely.

KS06 mixed played DC01 broad 12881 and R2 in both seats on all 124 maps. Each seat used one native actor at D0 repeat four. Each row counts positive assigned-slot activation counters in the edit window of up to four ticks. Unedited starts count as zero. All differences are release minus original per 100 assigned starts, with ± 1.96 paired map standard errors. These widths condition on the trained actors and omit training variation. The simulator pools bodies and ticks, so a slot event cannot establish movement success or exact sequence.

| Order | Starts | Edits | Dash | Dash change | Rock | Rock change | Terminal score change |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 2,976 | 247 | 3 → 162 | +5.34 ± 1.18 | 1 → 50 | +1.65 ± 0.54 | −0.20 ± 0.55 |
| Rock / Meteor / Dash | 496 | 80 | 3 → 44 | +8.27 ± 2.73 | 0 → 7 | +1.41 ± 1.16 | −0.81 ± 1.77 |
| Rock / Dash / Meteor | 496 | 0 | 0 → 0 | 0 | 0 → 0 | 0 | 0 |
| Meteor / Rock / Dash | 496 | 87 | 0 → 40 | +8.06 ± 2.66 | 1 → 43 | +8.47 ± 2.80 | −2.62 ± 2.01 |
| Meteor / Dash / Rock | 496 | 80 | 0 → 78 | +15.73 ± 3.74 | 0 → 0 | 0 | +2.22 ± 1.86 |
| Dash / Rock / Meteor | 496 | 0 | 0 → 0 | 0 | 0 → 0 | 0 | 0 |
| Dash / Meteor / Rock | 496 | 0 | 0 → 0 | 0 | 0 → 0 | 0 | 0 |
| Meteor / Dash / Rock vs DC | 248 | 45 | 0 → 43 | +17.34 ± 5.02 | 0 → 0 | 0 | +2.42 ± 3.15 |
| Meteor / Dash / Rock vs R2 | 248 | 35 | 0 → 35 | +14.11 ± 4.43 | 0 → 0 | 0 | +2.02 ± 2.84 |

There were 159 release-only Dashes and zero original-only. Rock had 49 gains and zero losses. No edit was possible in the three orders where Dash came before Meteor. This experiment measures Rock / Meteor / Dash and its permutations. [Matthew's sixteen written combos](KM01_RESULTS.md) include a separate double-Dash loadout.

## Did the original bot catch up?

The [secondary analysis](KB11_FOLLOW.md) was frozen before opening the results. It counts at least one event since the edit, through game end or the stated horizon. Each cell shows original → release. The final column compares the two Dash gaps within maps.

| Group | Dash by 4 | By 12 | By 60 | Change by 60, points | Gap at 60 minus gap at 4 |
|---|---:|---:|---:|---:|---:|
| All | 3 → 162 | 4 → 162 | 18 → 165 | +4.94 ± 1.13 | −0.40 ± 0.22 |
| Meteor / Dash / Rock | 0 → 78 | 1 → 78 | 10 → 79 | +13.91 ± 3.56 | −1.81 ± 1.15 |
| Same vs DC | 0 → 43 | 0 → 43 | 5 → 44 | +15.73 ± 4.81 | −1.61 ± 1.56 |
| Same vs R2 | 0 → 35 | 1 → 35 | 5 → 35 | +12.10 ± 4.25 | −2.02 ± 1.74 |

For the primary order the gap narrowed by nine starts, leaving 69 additional starts with a Dash and zero losses at 60 ticks. We cannot match individual casts across divergent trajectories. In all orders combined, 6, 8 and 26 edited pairs had at least one shortened window at 4, 12 and 60 ticks respectively. One release trajectory had an unidentified or changed controller triple by 60 ticks (R2, map 2, seat 0, Rock / Meteor / Dash). We retained its assigned slot. [Full timing counts](kb11_follow.json) include both directions for Dash and Rock, both arms and the union of shortened or changed windows.

### When the actor also requested Rock

| Order | Requested Rock | Edits | Immediate Dash | Immediate Rock | Terminal contribution per 496, points |
|---|---|---:|---:|---:|---:|
| Rock / Meteor / Dash | No | 73 | 3 → 44 | 0 → 0 | −0.81 ± 1.68 |
| Rock / Meteor / Dash | Yes | 7 | 0 → 0 | 0 → 7 | 0.00 ± 0.56 |
| Meteor / Rock / Dash | No | 43 | 0 → 40 | 0 → 0 | −0.60 ± 1.04 |
| Meteor / Rock / Dash | Yes | 44 | 0 → 0 | 1 → 43 | −2.02 ± 1.74 |
| Meteor / Dash / Rock | No | 31 | 0 → 30 | 0 → 0 | +0.81 ± 1.11 |
| Meteor / Dash / Rock | Yes | 49 | 0 → 48 | 0 → 0 | +1.41 ± 1.62 |

When both remaining buttons were down, only the earlier slot fired immediately after release in these recordings, when either fired at all. Opportunities and game states differ between orders. The experiment isolates the effect of clearing Meteor on these starts. It cannot isolate the effect of requesting Rock or establish that Dash itself caused a win.

## Full games

The original actor recorded 2,082 wins, 888 losses and 6 draws. Release recorded 2,076 wins, 894 losses and 6 draws. Neither arm timed out. Across the edits 32 results improved, 38 worsened and 177 tied. All 2,729 unedited pairs matched exactly. In Meteor / Dash / Rock, the counts were 20 better, 9 worse and 51 tied. In Meteor / Rock / Dash they were 5, 18 and 64. Neither rival alone resolved the score effect for the primary order. These secondary results have no multiple-comparison adjustment.

| Group | Pairs | Terminal | Through tick 600 | Late as draw |
|---|---:|---:|---:|---:|
| All | 2,976 | −0.20 ± 0.55 | −0.40 ± 0.40 | −0.17 ± 0.55 |
| DC | 1,488 | −0.60 ± 0.75 | −0.40 ± 0.47 | −0.57 ± 0.76 |
| R2 | 1,488 | +0.20 ± 0.85 | −0.40 ± 0.61 | +0.24 ± 0.85 |
| Seat 0 | 1,488 | −0.47 ± 0.78 | −0.57 ± 0.56 | −0.40 ± 0.75 |
| Seat 1 | 1,488 | +0.07 ± 0.74 | −0.24 ± 0.43 | +0.07 ± 0.71 |
| Meteor / Dash / Rock | 496 | +2.22 ± 1.86 | +1.01 ± 1.00 | +2.22 ± 1.92 |
| Meteor / Rock / Dash | 496 | −2.62 ± 2.01 | −2.22 ± 1.35 | −2.32 ± 1.91 |

Wins score one, draws half. The early column leaves unfinished games neutral. The last column recodes finishes from tick 6,960 as draws. The early loss across all starts was −0.403 ± 0.396 before rounding. [All 13 groups](kb11_report.json) preserve outcomes and counts.

[Machado et al.](https://arxiv.org/pdf/1709.06009#page=12) and the [ALE implementation](https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/main/src/ale/environment/stella_environment.cpp#L163-L233) distinguish selected actions from frame-level execution. ALE uses a different stochastic repeat mechanism. The [Faynt announcement](https://x.com/coatol5/status/2110093868658205184) describes broad play in another game. Neither supplies Bopl timing or human evidence.

## Verification

One CPU service, release ea21661b, invocation `b5cf4e858a69415dbda6b85bb565a93b`, 15:42:14–16:38:11 ET on 2026-12-14, zero restarts. Timing plan 24f16367 preceded closure. After external sealing, `kb11.py verify P C` replayed the native packets and `check_kb11.py P C` independently reproduced the report. A separate raw reader verified 71 source hashes, 18 input hashes, all 24 archives, every edit and all 65 paired estimates. Then [kb11_follow.py](kb11_follow.py) ran with P and C after three synthetic tests. A separate recount matched 924 counts and 168 estimates within 1e-12. No new games for the review.

- P `4e6de1cafa20ccc857c75f88e42e6e8a4e40b963cb19c2e2770bb0f9ea715df0`
- Physical plan SHA-256 `335e644328014cd3a2b1ffe3d9425e2d9f53f933833948f975560276c5b7c752`
- C `bd6b55cbdd2d3249b2a8ab502828b29ccf90ef0927f5580919170cdaa89e5c2c`
- Primary SHA-256 `402ee85643030e75d0d20920ebe9e9abd9df55855d595af4be5513546969b420`
- Timing SHA-256 `6531f233d080255b6955426253901ae27107d876ae8ca51b2647474a5e12aec9`
