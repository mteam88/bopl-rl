# KB09 exploratory finding · Dash after Meteor

The KS06 mixed actor sometimes got more Dashes by requesting Dash less often. In the selected **Meteor / Dash / Rock** order, all 35 extra next-window Dash activations followed the same original four-tick input. The actor pressed jump, Meteor and Dash together without Rock. The intervention kept jump and Meteor. It removed the Dash request once, then let the actor decide freely.

An independent tip prompted this review of the closed [KB09](KB09_RESULTS.md) openings. Two local counts agreed. The slot and original input were selected using these data. [The secondary KB10 plan](KB10_METEOR.md) commits to checking both on fresh games before inspecting their results. This work uses existing recordings only.

## Requests and activations

Among 2,976 starts, 1,291 had an edit and 1,171 continued in both arms. In 471 of these, only Meteor activated in both arms at the edit. All 471 had matching controller identities on the next decision. The rows below count requests and activations in that next four-tick window. Each change is per 100 **assigned starts** including zeros for all other pairs. Widths are 1.96 paired map standard errors across 124 maps.

| Group | Starts | Eligible | Dash requests, original → edit | Dash activations, original → edit | Activation change |
|---|---:|---:|---:|---:|---:|
| All orders | 2,976 | 471 | 249 → 164 | 24 → 56 | +1.08 ± 0.48 |
| Meteor / Dash / Rock | 496 | 184 | 95 → 81 | 20 → 55 | +7.06 ± 2.54 |
| Same order vs DC | 248 | 93 | 54 → 47 | 12 → 31 | +7.66 ± 3.73 |
| Same order vs R2 | 248 | 91 | 41 → 34 | 8 → 24 | +6.45 ± 2.96 |

In this order next requests fell 2.82 ± 1.70 points. The activation gain exceeded the other five orders' mean by 7.18 ± 2.54 points. Three original-only activations occurred in the other orders. Three of the six orders had no qualifying Meteor pair because Dash had priority. This contrast includes differences in opportunity.

Of 251 edits in the selected order, 104 had the original input above (button code 7 → 3). All 104 continued with a shared Meteor opening. Next requests were 88 → 78 and activations 20 → 55. Across the other 147 edits, including 80 shared Meteor openings, neither arm activated Dash on the next decision. Dropping the shared-opening requirement left the activation difference unchanged.

## A plausible explanation

In all 35 edit-only activations **both** actors in the paired comparison next requested Dash. Only the edited trajectory released Meteor. In 27 the next button codes were 15 → 13 and in eight they were 7 → 13, so eight also added Rock. Aim differed in 32. Across all 184 shared Meteor openings the unmodified actor activated Dash on 19/19 requests with Meteor released and 1/76 with it held. After editing those counts were 54/54 and 1/27. The exception in each arm argues against a universal release rule.

The simulator [checks held ability buttons](../../../native/src/rollout/mod.rs#L12430) while outside an active ability. [Releasing Meteor](../../../native/src/rollout/mod.rs#L14643) after its minimum hold can start a descent, and [landing can end the form](../../../native/src/rollout/mod.rs#L14872). A held Dash request could then become eligible on a later tick of the same decision. Meteor's internal descent is distinct from [entering the Dash slot](../../../native/src/rollout/mod.rs#L12710). The [event counters](../../bopl_puffer.h#L2093) span up to four ticks and [pool bodies](../../../native/src/rollout/mod.rs#L39678). They cannot establish exact tick order, movement success or a causal effect of releasing Meteor alone.

Early score across this entire order changed **−0.91 ± 1.62 points**. The 184 eligible pairs contributed −0.81 ± 1.48 points per 496 starts, with a descriptive mean of −2.17 among those 184. The original code 7 subset contributed −0.40 ± 0.97 points per 496 starts. No strength inference or policy change.

[Residual action prediction](https://arxiv.org/abs/2207.09705) and its [implementation](https://github.com/linYDTHU/Resolving_copycat_problems_via_residual_prediction) study copying prior actions during imitation. Our actor learned via RL. A useful teaching diagnostic here is to measure both the transition between requested buttons and which ability actually activated. The [Faynt announcement](https://x.com/coatol5/status/2110093868658205184) describes multi-character play elsewhere and supplies no evidence about this mechanism.

[Reconstruction](kb10_meteor.py) · [All groups](kb09_meteor.json). From the repository root in the KB09 CPU environment use `kb10_meteor.py kb09 af3b33f4a6ee1bde96cb4c12e02b97dcf2b9db8595f1aa0faed6ef920eab3783`. The reader first validates both closed sources. No new simulator calls.
