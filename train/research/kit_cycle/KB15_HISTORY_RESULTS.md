# KB15 · Extra buttons change the next Roll request. Jump alone misses much of the difference.

**In all 898 edited openings, changing just the displayed companion presses and their run lengths reproduced the stripped arm's next actor input, logits, updated memory and Roll probability exactly.** The legal masks matched in all 898. At the original jump setting, removing those presses reduced the probability of requesting Roll again from 57.58% to 47.23%, a change of **−10.35 ± 3.03 percentage points**. Actual requests fell from 517 to 427. This identifies a way the bot uses its recent inputs. It does not establish a win benefit.

[Design](KB15_HISTORY.md) · [Complete results by rival, order and jump history](kb15_history.json) · [Additional comparisons](kb15_context.json) · [Primary game results](KB15_RESULTS.md)

## Why the jump groups differed

The earlier sample showed a much larger drop in requests when the bot had pressed jump at Roll initiation. We asked the same frozen bot what it would do with the displayed jump off and on in **each** opening, preserving the incoming memory, aim, earlier actions and game state. Each entry measures the effect of removing the extra presses. The last column is the paired change in that effect when jump is shown as on.

| Starts | Edits / maps | Display off | Display on | On minus off |
|---|---:|---:|---:|---:|
| All | 898 / 107 | −15.83 ± 4.43 | −16.12 ± 4.34 | **−0.29 ± 5.69** |
| DC | 494 / 93 | −16.11 ± 5.86 | −14.72 ± 5.07 | +1.39 ± 6.62 |
| R2 | 404 / 89 | −15.48 ± 5.36 | −17.84 ± 6.42 | −2.35 ± 8.20 |
| Originally jump off | 349 / 67 | −0.54 ± 2.32 | −15.40 ± 6.97 | −14.86 ± 7.41 |
| Originally jump on | 549 / 91 | −25.55 ± 6.46 | −16.58 ± 4.98 | +8.97 ± 6.34 |
| Jump off one decision earlier | 527 / 89 | −26.15 ± 6.69 | −17.02 ± 5.89 | +9.12 ± 7.23 |
| Jump on one decision earlier | 371 / 72 | −1.17 ± 2.51 | −14.84 ± 5.75 | −13.67 ± 6.58 |

The pooled interaction includes zero. It averages responses in opposite directions. The difference in interactions between the original jump groups was +23.83 ± 9.08 points. Of the 349 starts with jump off, 314 had jump on one decision earlier. Only 57 of 549 with jump on had it on earlier. Across the 371 starts with an earlier press, displaying a fresh press instead of a continued press weakened the effect of removing companions by 7.78 ± 5.36 points. This changes both the older jump bits and the run length.

## A check with identical displayed buttons

**Post hoc.** Set the displayed button history to two decisions with no buttons, then jump and Roll alone, each with a one-decision run. With those same buttons, the mean probability of another Roll request was 72.99% in the originally jump-on group versus 9.76% in the jump-off group. The gap was **63.23 ± 9.49 points**, DC +67.84 ± 10.11 and R2 +57.16 ± 13.18. Aim, physical slot assignment, game state, timing and recurrent memory can still differ between groups.

The observed-jump probability effect differed by −16.04 ± 5.58 points between groups. One symmetric arithmetic split gives −2.95 ± 5.19 from averaging the two groups' within-start interactions equally, plus −13.09 ± 5.94 from comparing the groups after equally weighting both displayed jump settings within each. These terms sum to the observed difference. The first uses equal group weights, unlike the pooled interaction above. This split describes the sample and cannot assign causal responsibility to the remaining inputs.

**Decision.** Keep the actor unchanged. Stripping failed the original terminal test at −0.54 ± 0.70 points across 2,976 assigned pairs. No synthetic query entered a game. A request is distinct from completing a dash or winning. Next [separate aim, memory and the remaining observation](KB15_PAIRS.md) within matched maps and slot orders. Leave KS09 and KC16 independent.

## Checks and reproduction

Plan d0030d6e, implementation dadb70e7. The first synthetic width expectation omitted a factor of two in normalizing the fixture. Corrected the test before replay. Three synthetic tests passed. The independent KB15 checker passed. The guarded replay matched 24 prefixes of 61 decisions, 362,216 live pilot packets, both arms' incoming memory at the next decision and all original query cells. All 898 pairs had full button legality. The residual relative to real stripped probabilities was zero on every lane. A separate native replay regenerated both seats in R2 order 4 and matched 558 artificial and 186 real probabilities to within 2.3 × 10⁻¹⁶. A separate assignment and scalar reconstruction matched 153 estimates and widths within 1.5 × 10⁻¹⁴ points. The remaining cell had no support by definition. All 18 post hoc estimates and widths agreed with a second calculation within 10⁻¹² points. Widths are 1.96 paired standard errors across 124 map clusters, conditional on this checkpoint and simulator setting.

Using the [KB15 CPU rules](KB15.md#release), run [kb15_history.py](kb15_history.py) with `replay /tmp/FRESH/replay`, independently hash complete.json as H after clean exit, then run the same script with `score /tmp/FRESH/replay H`. Run [kb15_context.py](kb15_context.py) with `/tmp/FRESH/replay H` for the additional comparisons. The latter requires the exact sealed queries used here.

- H `925c296122e7261a079e75576191c7d8b77872ecb91ef00f50c8f345b15d8569`
- History report `c67a34a6ae9906909ea286c0cee0e469f3cd3cbc778ba8ee0aa18afb05c276ef`
- Context report `8b6001d4d2ca9c790e355e6163059d2d0b421aa1c9ac36c7a2fdc83ce2bbb240`

[Atrey et al.](https://arxiv.org/abs/1912.05743) and their [intervention code](https://github.com/KDL-umass/saliency_maps/blob/500aefc440b118d355122ae93579f0824b350390/utils/runIV_amidar_score.py#L8-L33) test changed observations in Atari. [TorchBeast](https://github.com/facebookresearch/torchbeast/blob/0af07b051a2176a8f9fd20c36891ba2bba6bae68/torchbeast/monobeast.py#L593-L610) supplies the previous action to the recurrent core. The [Faynt paper](https://arxiv.org/pdf/2610.02144#page=50) discusses recorded inputs and sampled play. Its [announcement](https://x.com/coatol5/status/2110093868658205184) describes a shared checkpoint across characters in another game. None supplies evidence about this Roll decision or human strength.
