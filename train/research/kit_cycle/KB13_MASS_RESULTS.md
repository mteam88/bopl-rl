# KB13 · The bot favors an early Roll in very few openings

Against Grenade / Dash / Missile, **46 of 2,808 ready openings accounted for 90.48 ± 4.69% of expected Roll requests** at decision 31. The bot assigned Roll at least even odds in those 46 openings and actually requested it in 43 of them. It requested Roll just three times in the other 2,762. The average request probability of 1.67% hides this concentration.

This is a post hoc calculation on the [original queries](KB13_HISTORY_RESULTS.md) and [memory substitutions](KB13_SEQUENCE_RESULTS.md). The KS07 mixed pilot had 2,976 paired starts, two rivals, both seats and all six orders. Both tapes had to be live with no earlier pilot ability request, full legal buttons, assigned kits and Roll ready at ticks 125–128. The recorded games used two reacting policies at D0 repeat four. No new games.

## Original histories

| Opposing kit | Pairs | Mean Roll probability | At least even odds | Share of expected requests there | Requests there / total | Expected disagreement on a second independent draw |
|---|---:|---:|---:|---:|---:|---:|
| Random | 2,808 | 4.15 ± 1.10% | 115 | 93.51 ± 2.48% | 111 / 122 | 0.71 ± 0.25% |
| Counter | 2,808 | 1.67 ± 0.85% | 46 | 90.48 ± 4.69% | 43 / 46 | 0.42 ± 0.19% |

Only four openings gave Roll at least even odds under both assignments. Switching to the counter lost 111 and gained 42 such openings, split 56 and 20 against DC, 55 and 22 against R2. The paired probability change was −2.48 ± 1.39 points. At the looser 1% threshold, 79 counter openings accounted for 99.84% of expected requests. Even the 90th percentile of the counter probability was only 1.84 × 10⁻⁸.

Disagreement is the mean of 2p(1 − p) for two independent draws of the Roll bit from the same distribution. It is theoretical and concerns one decision. The paired change was −0.29 ± 0.30 points, so the direction is uncertain. Randomness in earlier actions can change the history itself.

## Hold the current opposing fields fixed

What happens if the policy sees counter ability fields instead of random ones at decisions 0–30, while the fields at 31 remain identical between queries? Hold the rest of each recorded opening fixed and average the two backgrounds within a pair. Each column below changes **earlier** fields only. The interaction repeats the earlier sequence report's contrast on the same data.

| Pairs | Rival | Current counter | Current random | Interaction |
|---|---|---:|---:|---:|
| 2,808 ready | Both | −5.84 ± 1.57 | −1.90 ± 0.64 | −3.94 ± 1.39 |
| 1,379 ready | DC | −6.21 ± 2.12 | −1.89 ± 0.99 | −4.32 ± 2.02 |
| 1,429 ready | R2 | −5.48 ± 1.79 | −1.91 ± 0.72 | −3.58 ± 1.62 |
| 2,078 ready without earlier rival activation | Both | −5.87 ± 1.81 | −2.32 ± 0.83 | −3.55 ± 1.67 |

With the current counter fixed, earlier counter fields reduced mean Roll probability from 7.62% to 1.78%. The change was −5.83 ± 1.63 points on the random background and −5.85 ± 2.10 on the counter background. The two backgrounds respectively lost 167 and 172 openings at even odds and gained three and six. These counts come from the same 2,808 pairs. The 1.78% includes both backgrounds, whereas 1.67% above is the natural counter history alone.

**Limit.** A last-moment kit switch can itself be surprising and the substituted fields can contradict entities and movements. Earlier exposure and the absence of a sudden switch are confounded here. This shows sensitivity to history in the policy computation. It cannot establish that earlier Roll would activate, help win, or improve play against people.

## Decision and reproduction

Leave the actor unchanged. A blanket request at decision 31 would test many openings in which the policy assigned Roll almost no probability. The separate [KB14 primary](KB14.md) measures terminal value. The [frozen secondary](KB14_RANK.md) asks whether even relative preference within a world predicts later behavior and the benefit of acting sooner. Report both absolute effects and the paired contrast, even if the primary fails.

For the distinction between ranking by expected benefit and predicting behavior, see [Yadlowsky et al.](https://arxiv.org/abs/2111.07966) and [grf's definition](https://github.com/grf-labs/grf/blob/master/r-package/grf/R/rank_average_treatment.R#L1-L24) (blob 7d9ec74b110a0f9daf124a65a8fd6adce163eab5). KB14 uses paired simulated outcomes at a single fraction within each world. It does not estimate the integrated metric. The [Faynt announcement](https://x.com/coatol5/status/2110093868658205184) and [paper](https://arxiv.org/abs/2610.02144) describe a shared policy in another game. Their controller prediction and win-rate rankings differed, and some opponents had unequal delays. They provide no local performance estimate.

Use the artifact Python on CPU with -B, one thread and CUDA hidden. Run [kb13_mass.py](kb13_mass.py) with the verified history and sequence replay directories as arguments. Both manifest hashes and all 24 query file hashes are checked. All 11,232 overlapping probabilities match exactly. Clip FP32 summation overshoot at one. Each ± is 1.96 map-clustered standard errors using all 124 maps and the [original ratio calculation](KB13_HISTORY.md), weighting the share denominator by expected requests. Independent recounts matched the contrasts and threshold counts, with sampled bits and readiness checked against 24 original tapes.

- Reader SHA-256 `58c4533f78562761078d7e3d0c7897d805c24a433cdc62ca7476aa91736d8fc5`
- [Full results](kb13_mass.json) SHA-256 `752ab4185ba86ac309c49807e8b90baf36b3d1c12131396ef7ed325ef6e7a00d`

## The bot almost always asked for several abilities together

At decision 31 the bot made **124 ability requests against random kits and 46 against the counter** across the same 2,808 pairs. Roll was part of 122 and 46 of those requests respectively. Every one of the 168 Roll requests activated Roll and included another ability button. None of the other buttons pressed alongside Roll had a ready timer. At this decision almost the entire difference in sampled Roll use came from whether the bot pressed any ability.

All 168 starts continued to the next decision with all 16 button codes legal. The counts below include decision 31 and stop at the first observed release. No run ended with an unfinished observation before decision 16 of the run. The populations differ, and the counter counts came from only 19 maps.

| Kit | Rival | Ready | Activated / maps | Held ≥2 | ≥4 | ≥8 | ≥16 |
|---|---|---:|---:|---:|---:|---:|---:|
| Random | DC | 1,379 | 63 / 34 | 61 | 58 | 53 | 31 |
| Random | R2 | 1,429 | 59 / 32 | 52 | 48 | 43 | 35 |
| Counter | DC | 1,379 | 22 / 13 | 17 | 17 | 16 | 13 |
| Counter | R2 | 1,429 | 24 / 13 | 19 | 19 | 18 | 15 |

The bot kept pressing Roll on the next decision in 113/122 random openings (92.62 ± 7.20%) and 36/46 counter openings (78.26 ± 18.80%). In 148 of these 149 continuations it pressed all three abilities and jump. The paired KB14 edit adds only Roll and leaves the next decision to the policy. The [component logic](KB14_FOLLOW.md) distinguishes activation, charging, cancellation and release. This evidence concerns the input sequence and activation only. A held button does not establish a completed dash.

An independent recount matched all four duration counts for both rivals on both assignments. The next-decision button combinations and readiness of other buttons were examined after seeing the counts. Use [kb14_follow.py](kb14_follow.py) with arguments `kb13 HISTORY_DIR` on CPU. Reader SHA-256 `453ebf632b6e6d676d64ea65e88573a2fdea6ad193a1d1bd824d555557d5d5ed`, [report](kb13_follow.json) SHA-256 `d167120692042203612405a8766322d0a41cc3acb55158ebae33f8082ea3ef6a`.
