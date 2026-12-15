# KB18 · What changes alongside the Beam timer?

**Current observations outside the Beam timer and displayed action history contributed +4.64 ± 1.71 percentage points** to the rise in Beam request probability between consecutive decisions. The displayed action history added +1.94 ± 1.13 and the change in incoming recurrent memory added +0.45 ± 0.21. These three terms account for the [previously unexplained +7.03 ± 2.44](KB18_READINESS_RESULTS.md). The timer itself contributed +13.49 ± 3.21 of the total +20.52 ± 5.01.

[Design](KB18_CONTEXT.md) · [All 54 estimates and widths](kb18_context.json) · [Replay and scoring](kb18_context.py)

## Same openings, two timer settings

We kept all 486 eligible openings after Roll from 2,976 assignments, across six slot orders and two seats. Of these, 104 naturally requested Beam and 382 sampled no ability. We included both groups regardless of the sampled action. Each column below is a signed contribution in percentage points.

| Request | Rival | Eligible / assigned | Maps | Rest of observation | Displayed actions | Incoming memory |
|---|---|---:|---:|---:|---:|---:|
| Beam | Both | 486 / 2,976 | 98 | +4.64 ± 1.71 | +1.94 ± 1.13 | +0.45 ± 0.21 |
| Beam | DC01 broad 12881 | 292 / 1,488 | 83 | +3.10 ± 1.24 | +1.07 ± 1.23 | +0.44 ± 0.24 |
| Beam | R2 | 194 / 1,488 | 59 | +6.97 ± 3.63 | +3.25 ± 2.05 | +0.46 ± 0.38 |
| Any ability | Both | 486 / 2,976 | 98 | +4.64 ± 1.71 | +1.85 ± 1.11 | +0.45 ± 0.21 |
| Any ability | DC01 broad 12881 | 292 / 1,488 | 83 | +3.09 ± 1.24 | +0.91 ± 1.18 | +0.44 ± 0.24 |
| Any ability | R2 | 194 / 1,488 | 59 | +6.97 ± 3.63 | +3.25 ± 2.05 | +0.46 ± 0.38 |

For each timer setting we switched the three blocks from earlier to later in all six possible orders, averaged each block's marginal effects, then averaged across timer settings. This preserves the original timer allocation. We took absolute values only after averaging within each opening. Widths are 1.96 paired standard errors from ratio residuals across all 124 maps including empty maps, conditional on these policies.

| Beam across both rivals | Mean absolute contribution | Contribution with later timer minus earlier |
|---|---:|---:|
| Rest of observation | 5.34 ± 1.64 | +0.13 ± 2.01 |
| Displayed actions | 3.27 ± 0.98 | +1.07 ± 1.59 |
| Incoming memory | 0.82 ± 0.23 | +0.01 ± 0.33 |

All three pooled timer interaction intervals include zero. Displayed actions show some cancellation across openings. The memory contrast measures one step of change and says little about the value of longer memory. The remaining input includes the clock, other ability state, players and world geometry. Even [derived rays](../../bopl_rays_v4.h#L330) can reflect past actions. Swapping blocks can create inconsistent inputs. No changed action or memory entered subsequent play.

**Decision.** Keep the actor unchanged. [Forcing the request](KB18_RESULTS.md) yielded −0.49 ± 0.66 score points over all 2,976 pairs. To identify a more specific trigger, next separate own ability state from player, geometry and clock inputs while conserving the observation term. A prospective game test would still be needed to show value.

## Verification

Design 4b291706. Four synthetic tests passed on CPUs 6 and 5. A separate oracle checked 22 synthetic panels, 60,480 values and 396 estimates with widths. The guarded CPU 5 replay matched 417,452 live pilot packets, natural logits, memory, displayed actions including run lengths and all 3,888 prior probabilities. Independent reconstruction matched 107,136 assignment bytes, all 486 openings, nine denominators and 54 estimates and widths within 1.8 × 10⁻¹⁵ points. A separate native replay of R2 order 4 matched 34,162 live packets and 1,632 probabilities from 51 openings exactly. Offline simulator only.

Use the [sealed readiness replay H](KB18_READINESS_RESULTS.md#verification) as OLD in the original guarded environment. Run `kb18_context.py replay OLD /tmp/FRESH/replay`, externally hash complete.json as J and run `kb18_context.py score OLD /tmp/FRESH/replay J`.

- Replay `/tmp/kb18-context.cVCSjzx4/replay` J `28314e2be858e975780227715875d5b1d3acd1af53b7797c83d71c3903f3c256`
- Report `548ace21029dd3bbffb9d1ae0e76fbc9f9fc7b41cc798c2048bfd11505ad7857`
- Independent recount script `d013b0d138b3a818737b1f19f5a75ca93eb376eddf96fd5aa4a207b42fcf1b10`
- Independent native output `90b805ec0fd6430c7e3f522eca4132ae168b8f4a4f4331afc515b3f6215a085e`

[Atrey et al.](https://arxiv.org/abs/1912.05743) motivate controlled interventions when interpreting RL policies. [ExactExplainer](https://github.com/shap/shap/blob/main/shap/explainers/_exact.py#L23-L34) discusses exact enumeration and structured masking. We computed the registered paths directly. The [Faynt announcement](https://x.com/coatol5/status/2110093868658205184) concerns another game and contributes no evidence to this evaluation.
