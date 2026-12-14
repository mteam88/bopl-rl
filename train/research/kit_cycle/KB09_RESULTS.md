# KB09 · Keep the original Rock / Meteor / Dash opening

The [registered comparison](KB09.md) found no clear advantage for Dash over the competing ability on the same opening. Each unconditional choice lost early score against the original. Keep the learned policy. The records cover only the first 600 ticks of previously studied simulated games.

## Paired results

The same 2,976 KS06 mixed starts include six permutations, both seats and two reacting rivals on all 124 maps. On 1,291 starts Dash and at least one other ability were requested, ready by timer and legal individually with the original jump. The competing request was Rock on 318 and Meteor on 973. Each edit keeps aim, hold and the rival's packet fixed for one decision. Both actors react freely afterward. The remaining 1,685 starts are identical across arms.

| Request | Wins | Losses | Draws | Ongoing | Immediate Dash / Rock / Meteor / none |
|---|---:|---:|---:|---:|---:|
| Original | 1,152 | 316 | 7 | 1,501 | 610 / 200 / 472 / 9 |
| Dash only | 1,102 | 331 | 6 | 1,537 | 1,282 / 0 / 0 / 9 |
| Other only | 1,113 | 391 | 7 | 1,465 | 0 / 310 / 972 / 9 |

| Difference | Early points ± 1.96 map SE | Better / worse / tied among triggers | DC | R2 |
|---|---:|---:|---:|---:|
| Dash − other | +0.82 ± 1.38 | 325 / 292 / 674 | +1.24 ± 1.77 | +0.40 ± 1.81 |
| Dash − original | −1.09 ± 0.95 | 163 / 216 / 912 | −0.71 ± 1.37 | −1.48 ± 1.23 |
| Other − original | −1.92 ± 0.96 | 152 / 236 / 903 | −1.95 ± 1.23 | −1.88 ± 1.25 |

Early score is 50 × (wins − losses) divided by all starts, with draws and unfinished games both neutral. Rock contributed −0.59 ± 0.72 and Meteor +1.41 ± 1.09 to the primary difference, each using all 2,976 starts. The two choices differ in frequency and circumstances. The fixed aim may suit one ability better.

## Exploratory slot priority

Recombine the two measured alternatives using just pre-step slot order. Of the two competing requests, Dash came earlier in 611 openings and later in 680. Keeping only the earlier one reproduced the original activation counts on all 1,291 triggers, including the nine without an activation.

| Difference | All starts | DC | R2 |
|---|---:|---:|---:|
| Earlier − original | +0.08 ± 0.54 | +0.27 ± 0.70 | −0.10 ± 0.76 |
| Later − original | −3.09 ± 1.09 | −2.92 ± 1.66 | −3.26 ± 1.39 |
| Earlier − later | +3.18 ± 1.11 | +3.19 ± 1.68 | +3.16 ± 1.46 |

This split was chosen after seeing the results. A later-slot choice changes which ability fires and how the next input is sampled. The contrast cannot separate those effects. The comparison to the original gives no reason to force the earlier button alone.

## Why the next aim changed

Dropping the later requests preserved the measured immediate activations but changed the pilot's next input in 689 of the 1,171 pairs where both continued. The other 120 ended together. The rival's next input matched every time. The pilot changed aim in 675 pairs and buttons in 160, with overlap. Hold never changed. Even among 1,011 pairs with identical next buttons, 529 changed aim. The median shortest angle change across all 1,171 pairs was 4.24°, or 12.71° among changes. In 162 pairs the change exceeded 45° and in 37 it exceeded 90°.

Replaying all 36 tapes in the pinned native evaluator identified exactly which inputs differed at that next decision. Both legal masks matched. The pilot differed only in the previous buttons and their consecutive hold lengths (columns 171, 172, 176 and 177). The rival differed only at 4801–4802 in the privileged block excluded by the actor. See [history encoding](../../bopl_puffer.h#L939), [opponent features](../../bopl_obs_v4.h#L433) and [actor inputs](../../../eval/gpu_eval.py#L245). The original sample and recurrent transition were preserved by the [one-step edit](kb05.py#L57). These observations isolate which inputs can drive the immediate response under matched sampling. They cannot distinguish the effect of a button from its hold length, establish intent or guarantee identical hidden simulator state.

Of the 1,171 pairs, 919 dropped one request and 252 dropped two. The next action pressed at least one of the dropped buttons in 274 originals and 192 edits. Both did so in 185 pairs, only the original in 89 and only the edit in seven. Across all starts this changed immediate repetition by −2.76 ± 0.82 points. A repeated request need not activate. Copying just the ability that fired during consolidation can discard information used to aim next. Before using that idea for training, test whether the effect predicts full-game outcomes on fresh starts with multiple rivals. Preserve the complete requested action and distinguish it from what fired in future film analyses.

## Verification

Service bopl-kb09 closed cleanly at 10:26:12 ET on Dec 14, invocation `492e2894bf104cbc8c043fc31c4d5c18`, release f03ba171, zero restarts. The [report](kb09_report.json) passed native replay, separate CPU verification and independent reconstruction of all 13 groups. Separate raw recounts agreed on the [priority comparisons](kb09_priority.json) and [feedback counts](kb09_feedback.json).

Use the KB09 CPU environment with P `95172cc51fa89bb0339a268a13abd34130c3a4e47556074e8b2e1e7dcd4fadce` and C `af3b33f4a6ee1bde96cb4c12e02b97dcf2b9db8595f1aa0faed6ef920eab3783`. Run `kb09.py verify P C`, `check_kb09.py P C`, `kb09_priority.py P C` and `kb09_feedback.py P C` separately from the repository root. The last two emit the exploratory reports to standard output.
