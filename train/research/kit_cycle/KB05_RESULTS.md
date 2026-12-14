# KB05 · Choosing Bow alone cost early wins

When the student requested both ready abilities, forcing Drill alone beat forcing Bow alone by **2.23 ± 1.10 percentage points** in early score contribution. The original multi-button input was already competitive. Against it, Drill alone gained just **0.27 ± 0.83** and Bow alone lost **1.97 ± 0.95**. Keep the original policy. These are offline opening results on previously examined positions. More than half the games were still going at the cutoff.

[Protocol](KB05.md) · [All 13 groups](kb05_report.json) · [Secondary plan](KB05_FOLLOW.md) · [Sequence results](kb05_follow.json) · [Original readiness analysis](READINESS.md)

## What changed

Of 2,976 paired openings, 1,253 reached an eligible joint request before the first cast. For one four-tick decision the pilot used only Bow or only Drill, preserving jump, aim, hold and the rival's input. Both players continued reacting. The other 1,723 openings stayed identical across all three arms. The angle came from the original request. Both edits also removed Mjolnir when requested (989 of 1,253). A different aim or retaining Mjolnir could give different results.

| Input at the decision | Wins / losses / draws through 600 | Ongoing | Contribution | Arrows / lethal hits |
|---|---:|---:|---:|---:|
| Original | 927 / 374 / 12 | 1,663 | 9.29 pp | 2,538 / 90 |
| Bow alone | 844 / 408 / 15 | 1,709 | 7.33 pp | 3,009 / 88 |
| Drill alone | 956 / 387 / 15 | 1,618 | 9.56 pp | 2,153 / 99 |

Contribution is 50 × (wins − losses) divided by all starts. Widths are 1.96 paired map standard errors over 124 maps with fixed pilots, worlds and opponents. A draw and an unfinished game each contribute zero at this cutoff. Among edited starts, Drill scored higher than Bow in 378, lower in 266 and tied in 609. Against the original it scored higher in 261, lower in 250 and tied in 742. Bow alone lost 83 early wins and added 34 early losses despite firing 471 more arrows.

Drill minus Bow was positive by point estimate for all six orders, both seats and both rivals. The contrast was +3.70 ± 1.58 against DC01 broad 12881 and +0.77 ± 1.56 against R2, each on 1,488 starts. With Bow earlier in the kit it was +2.18 ± 1.44 and with Drill earlier +2.28 ± 1.52. Each rival saw different worlds. The splits are descriptive.

## Why counting button presses overstates combo use

At the original decision 583 openings activated Bow, 614 Drill, 47 Mjolnir and nine activated nothing. Each edit activated the chosen ability 1,244 times with nine empty windows. Keeping only the earlier of Bow and Drill reproduced the original activation pattern in 1,206 of 1,253 windows, including nine empty windows. Its early contribution still fell by 0.82 ± 0.76 points relative to the original over all starts. Keeping only the later one matched nine windows and changed contribution by −0.87 ± 0.94. Both comparisons include all edited openings, regardless of activation agreement.

| Input | Bow legal next / comparable next decisions | Bow requested next | Both activated within 12 / 60 / 300 ticks |
|---|---:|---:|---:|
| Original | 0 / 1,251 | 0 | 0 / 186 / 672 |
| Bow alone | 0 / 1,247 | 0 | 0 / 237 / 969 |
| Drill alone | 1,252 / 1,252 | 1,219 | 0 / 183 / 507 |

Each sequence count includes all 1,253 triggers, starting with the edit window. Both activations must occur in distinct four-tick windows with matching controller IDs. No tied first windows. For the next decision only, one original game ended and one changed controller IDs, three Bow games ended and three changed IDs, and one Drill game changed IDs.

The [Bow release rule](../../../train/bopl_puffer.h#L1376) makes another free Bow press illegal immediately after pressing Bow. After Drill alone, the student requested Bow on 1,219 next decisions. **Zero of those 1,219 requests activated Bow in that window.** A separate exploratory recount found 1,213 of the requests followed an actual Drill activation. The Bow timer flag was up on all 1,244 comparable decisions following a Drill activation. The simulator [enters the Drill form](../../../native/src/rollout/mod.rs#L13717) and [gates ordinary ability entry](../../../native/src/rollout/mod.rs#L12429) while in an ability. This is consistent with a legal request being ineffective at that moment. The tapes do not directly identify the active form throughout each window.

Drill alone produced **462 fewer** two-ability sequences by 300 ticks after the edit than Bow alone, a difference of −15.52 ± 2.17 points over all starts, while scoring better early. Optimizing raw presses or even combo counts could reward worse openings. Retain the multi-button input. Fresh full games would be required for a strength claim. No action labels, promotion or human inference.

## Did this happen in natural play?

The 1,219 immediate Bow presses above came after an imposed Drill choice. One decision later, 1,217 still had matching controller IDs. Every one had a ready Bow timer and a blocked Bow button. One game ended and one changed IDs. A separate analyst reproduced the mask and sequence counts.

To check how much this matters without an intervention, [replay the original student inputs](drill_exit.py) and inspect the [actor-visible active flag](../../../train/bopl_rows_v4.h#L643) before each decision. The [counts by rival](drill_exit.json) are exploratory. All twelve original KB04 tapes, including the rival inputs, terminal times and outcomes, reproduced exactly. No new games were sampled.

- Of 838 openings with Drill first by tick 300, 798 had a timer-ready Bow press that could legally be removed, with hold index zero, within the next three decisions. On the first such request in each game, 796 still showed Drill active and zero activated Bow in that window.
- The first subsequent observation with Drill inactive was available in 520 openings. In 307 the tape ended before such a sample and in 11 the controller or slot ownership became ambiguous first. Among the 520, Bow's timer was low in 66, all following a Bow activation. In 41, Bow was ready but blocked after a preceding Bow request. A locked hold would have preserved that request.
- In the remaining **413** observations, the Bow timer was ready and a Bow code was legal. Only **40** requested Bow and **29** activated it in that window. There were also 67 openings with a Bow activation during a window that began with Drill active. The four ticks can straddle a transition. Suppressing all Bow presses during Drill risks losing these activations.

The first inactive flag gives only a sampled time. [Teleport or Blink can clear the flag](../../../native/src/rollout/mod.rs#L42936). A legal button with a ready timer does not guarantee a cast or a useful shot. The larger question is whether the student correctly passes up the 373 available windows without a request. A fresh paired test could add Bow for one legal decision there while preserving aim, jump and other buttons, then follow both players to termination. Do not select on whether the edit produces a cast.

## Reproduction

Service bopl-kb05, Dec 14 2026 03:41:11–03:49:51 ET, invocation `16a41bc65cbc4a21be3f5c9ff57376de`. Release 29ec53e0, secondary analysis defined in ced16bfb during sealed collection. The actors reproduced all twelve original tapes. Native CPU replay matched all 24 edited tapes. The separate verifier and independent reconstruction agreed on the assignments, interventions and all 13 groups.

From the repository root use the artifact venv, CPU 5, nice 19, one thread, CUDA hidden, TF32 disabled and no inherited BOPL settings.

```sh
d=train/research/kit_cycle
P=3c9940736d1a7e6f4fc2ec0fac9a8694f0f37b7c70058bd6fdc705ebdc8f0c2f
C=5a28ba8cc7a72d0b2d70a53a84259de81b2cfe22cee3fa51ee5b1b4b78afe6b8
python -B "$d/kb05.py" verify "$P" "$C"
python -B "$d/check_kb05.py" "$P" "$C"
python -B "$d/kb05_follow.py" "$C"
python -B "$d/drill_exit.py"
```

For the exploratory next-decision count, use the same verified records as [the secondary reader](kb05_follow.py). For each triggered Drill branch take rows t and t+1, skipping missing or changed controllers on the second row. For zero-based Bow slot b and Drill slot d, count column 1 bit (2 << b), column 12+b activation and column 9+b readiness at t+1. Check column 12+d at t for the preceding Drill activation.

The natural-play reader passed three synthetic tests and separate source review. Its output SHA-256 is `fb9e5cebc04c064cab51ed5e867d61475252a250c4650259f628499aae881d36`.

Report SHA-256 `47dfdf5c7d11250440d1454c151fbde56d8edbfb7038e814d2dbdf2c2caf45c1`. Secondary SHA-256 `763a7c34d6f675553a8da34315f56ddda695febd0ad2165fea67dad9d63b7309`.
