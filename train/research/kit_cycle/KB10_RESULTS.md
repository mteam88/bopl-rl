# KB10 · Dropping competing requests once did not establish a full-game gain

The KS06 mixed actor played both seats on all 124 maps against two reacting rivals. The [registered intervention](KB10.md) kept the earlier of the two eligible requests for one decision with the original jump, aim and duration. It changed full-game score by **+0.57 ± 0.80 percentage points** across 2,976 paired starts. The interval includes no effect. Keep the original policy.

[All 11 groups](kb10_report.json) · [Prior openings](KB09_RESULTS.md) · [Secondary plan](KB10_METEOR.md)

## Primary comparison

| Arm | Wins | Losses | Draws | Wins / losses through 600 | Wins / losses from 6,960 |
|---|---:|---:|---:|---:|---:|
| Original | 2,111 | 858 | 7 | 1,137 / 360 | 90 / 202 |
| Earlier only | 2,127 | 840 | 9 | 1,150 / 354 | 89 / 200 |

Neither arm timed out. Among 1,254 edits, 92 results improved, 76 worsened and 1,086 tied. The other 1,722 games per arm reproduced exactly. Wins score one, draws half and losses zero. All differences are edited minus original with 1.96 paired map standard errors. These widths describe this actor and these simulated opponents. They omit training-seed variability.

| Starts | Pairs | Terminal, pp | Through 600, pp | Late as draw, pp |
|---|---:|---:|---:|---:|
| All | 2,976 | +0.57 ± 0.80 | +0.32 ± 0.46 | +0.55 ± 0.79 |
| DC01 broad 12881 | 1,488 | +1.01 ± 1.29 | +0.03 ± 0.60 | +1.01 ± 1.25 |
| R2 | 1,488 | +0.13 ± 0.89 | +0.60 ± 0.66 | +0.10 ± 0.88 |
| Seat 0 | 1,488 | −0.20 ± 1.01 | 0.00 ± 0.66 | −0.30 ± 0.98 |
| Seat 1 | 1,488 | +1.34 ± 1.40 | +0.64 ± 0.75 | +1.41 ± 1.35 |

The early column counts finishes through 600 with unfinished games neutral. Late as draw recodes finishes from tick 6,960. Both retain all starts. All six individual order intervals include zero.

## Next decision

All 1,254 edits preserved the immediate three-slot activation counts. Both games continued in 1,153 pairs. Next aim differed in 655, including 176 changes above 45 degrees. The next button code differed in 162. Even among 991 pairs where those buttons agreed, aim changed in 507. The rival's next packet never differed.

The pilot requested at least one removed button again on the next decision in 274 original and 187 edited trajectories. Incidence across all starts fell **2.92 ± 0.78 points**. This reproduces the history sensitivity found in KB09. The experiment held aim fixed at the edited decision, even though the original buttons helped determine it. It measures a specific execution change. Retraining on simplified labels remains untested.

## Meteor followed by Dash

[KB09](KB09_METEOR.md) suggested that fewer requests could produce more actual Dashes in **Meteor / Dash / Rock**. We froze the [secondary comparison](KB10_METEOR.md) and original input split before KB10 closed. The reversal repeated on fresh starts against both rivals.

Of 1,153 continuing pairs, 463 had exactly one Meteor activation and no other activation in both arms at the edit. One lacked valid next controller IDs in both arms (DC, map 60, seat 1, Meteor / Rock / Dash). That leaves 462 eligible pairs. The table counts Dash button requests and positive Dash slot telemetry on the next four-tick decision. Each difference uses **all assigned starts** in that row, counting other pairs as zero.

| Order | Starts | Eligible | Requests, original → edit | Request change, pp | Activations, original → edit | Activation change, pp |
|---|---:|---:|---:|---:|---:|---:|
| All six | 2,976 | 462 | 251 → 158 | −3.13 ± 0.76 | 14 → 47 | +1.11 ± 0.39 |
| Meteor / Dash / Rock | 496 | 171 | 90 → 71 | −3.83 ± 2.10 | 12 → 46 | +6.85 ± 2.27 |
| Same order vs DC | 248 | 80 | 46 → 35 | −4.44 ± 3.18 | 6 → 20 | +5.65 ± 2.80 |
| Same order vs R2 | 248 | 91 | 44 → 36 | −3.23 ± 2.69 | 6 → 26 | +8.06 ± 3.44 |

All 34 additional activations occurred in Meteor / Dash / Rock. Across the other five orders combined, activations went from two to one. That single original-only activation was in Rock / Meteor / Dash, with next buttons 12 → 0 and a change in aim. The selected order exceeded the other orders' mean activation change by 6.90 ± 2.27 points. Slot order affects the opportunity to make this edit.

In **all 34 gains**, both versions next pressed Dash and only the edited version released Meteor. The next button codes changed from 15 to 13 in 30 cases and from 7 to 13 in four, adding Rock in those four. Aim changed in 30. Among the original actor's 90 Dash requests, 12/13 activated when it released Meteor and 0/77 when it held Meteor. For the edited actor the counts were 46/48 and 0/23. [Simulator timing](KB09_METEOR.md#a-plausible-explanation) makes a release followed by a Dash within four ticks plausible. These counts cannot isolate the release from the other changes or resolve the exact sequence within the window.

### What the bot knew at the first decision

In the selected order, 33 of the 34 gains followed a simultaneous jump + Meteor + Dash request without Rock. The edit dropped Dash for that decision alone (code 7 → 3). All 266 edits had a live next decision with valid identities in each arm. Counting every next Dash activation without conditioning on Meteor gave identical results. Both contributions below divide by 496 starts, including 230 unedited pairs.

| Original input | Edits | Eligible | Requests | Activations | Activation contribution, pp | Terminal score contribution, pp |
|---|---:|---:|---:|---:|---:|---:|
| Jump + Meteor + Dash | 89 | 89 | 78 → 69 | 12 → 45 | +6.65 ± 2.25 | −0.20 ± 1.64 |
| Other edits | 177 | 82 | 12 → 2 | 0 → 1 | +0.20 ± 0.40 | −0.71 ± 1.99 |

Across the full order, terminal score changed **−0.91 ± 2.72 points** and early score −0.40 ± 1.46. The 171 eligible pairs contributed −0.40 ± 2.10 terminal and −0.50 ± 1.36 early points per 496 starts. Their conditional differences were −1.17 and −1.46 points. Eligibility depends on events after the edit. These descriptive outcomes do not establish that an extra Dash helps or hurts.

Keep the full button sequence, aim and actual slot activations when checking specialist transfer. Additional Dashes alone do not justify a training reward or a policy change. This comparison uses Rock, distinct from [Matthew's double Dash combo](KM01_RESULTS.md). All evidence here comes from the offline simulator.

## Verification

The single reserved CPU run used release c3dcbf66, service bopl-kb10-priority, invocation `8a120f9c1b8e423b88d942446c17f05f`. It ran from 11:42:43 to 12:42:08 ET on 2026-12-14 with zero restarts. Each seat used one native actor, D0 repeat four. The secondary plan and input split landed in ff977fae and 15d5f5ed, the reader and four synthetic tests in aa626ce2.

After clean closure we sealed the completion digest externally. In the [registered CPU environment](KB10.md#release), `kb10.py verify P C` replayed the native packets and `check_kb10.py P C` independently reconstructed the report. A separate review matched 24 archives and all 231 group fields. Then [the secondary reader](kb10_meteor.py) ran as `kb10_meteor.py kb10 C`. A separate recount from raw records matched the split, both exceptions and the score differences. No new games were run for this review.

- P `619ff86cc7065e12834e388fe1403d6aab88e5a865004f32704cf96d56139584`
- Physical plan SHA-256 `c7f86e8a4ac827f97ae55743fd8440ec84ac2d335ccace3073f32579e9abd339`
- C `7a762d6ca6d7bb6698281436062339d33eb728648b41da4d272d8448264038d5`
- [Primary report](kb10_report.json) SHA-256 `788204b0127e993aedd3741c37a4d0e6ca66917dd2efcaca597b2a767d2dadca`
- [Secondary counts](kb10_meteor.json) SHA-256 `272399c6af4b089c17c029994563f384d242e2554eb2224686e9e5ad24cb3525`
- [Separate exploratory KB09 counts](kb09_meteor.json) SHA-256 `2450ba3195b34f0fe910cb7ac6172df4388a83716b3bbbf316aef7ed299c12c5`
