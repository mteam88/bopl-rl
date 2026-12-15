# KC16 · The higher learning rates did not qualify

The mixed actor scored **70.83%**, ahead of matched ordinary RL by **4.53 ± 0.99 percentage points** and the cheap specialist weight merge by **4.16 ± 1.00**. With the seed and practice table fixed, increasing both learning rates by 50% added only **0.14 ± 0.82**. The interval extends from −0.69 to +0.96. The change missed the required one point, a positive lower bound and a positive mean against K2.

The sole other failure was the three-point margin over the midpoint of this candidate and its founder. The gain was **2.25 ± 0.89**. The original-rate control gained 2.991 ± 0.911 against its own midpoint, also below three and ineligible by design. **No nominee or independent confirmation.** Keep the original rates for future controls.

[Protocol](KC16.md) · [Training](KS09_RESULTS.md) · [Decision rules](KS09.md#frozen-decision) · [All 107 groups and seats](kc16_score.json) · [Phases and failures](kc16_phases.json) · [Other kits](kc16_retention.json)

## Higher rates against each reference

Scores count draws as half. Overall gives equal weight to Roll, Bow and other kits, covering 15,872 starts per actor, 7,936 per rival. These are paired score differences in points against DC01 broad 13137 and K2. The specialist midpoint averages two specialist models. Each founder midpoint averages the corresponding trained actor and its starting weights.

| Reference | Overall | DC01 | K2 |
|---|---:|---:|---:|
| Original rates | +0.14 ± 0.82 | +0.57 ± 1.22 | −0.29 ± 1.13 |
| Matched ordinary | +4.53 ± 0.99 | +5.81 ± 1.41 | +3.26 ± 1.38 |
| Founder + higher midpoint | +2.25 ± 0.89 | +2.65 ± 1.23 | +1.84 ± 1.22 |
| KS07 mixed | +0.90 ± 0.85 | +1.28 ± 1.31 | +0.52 ± 1.02 |
| KS08 mixed | +0.97 ± 0.82 | +0.86 ± 1.34 | +1.08 ± 0.99 |
| KS06 specialist midpoint | +4.16 ± 1.00 | +6.05 ± 1.34 | +2.27 ± 1.38 |
| KC08 student | +4.78 ± 0.90 | +6.10 ± 1.36 | +3.46 ± 1.12 |
| KC05 | +8.34 ± 1.07 | +10.58 ± 1.56 | +6.09 ± 1.40 |
| Founder | +8.10 ± 0.95 | +10.85 ± 1.42 | +5.34 ± 1.23 |

Each actor played 27,776 games. The W / L / D counts below cover the 15,872 overall starts. The 11,904 Brawl starts include 1,984 in the original order and have separate retention checks.

| Actor | Roll | Bow | Other | Overall | W / L / D | Original Brawl | All Brawl |
|---|---:|---:|---:|---:|---:|---:|---:|
| Higher rates | 81.77 | 72.01 | 58.71 | 70.83 | 11373 / 4280 / 219 | 77.52 | 77.48 |
| Original rates | 82.24 | 69.90 | 59.93 | 70.69 | 11341 / 4346 / 185 | 76.84 | 76.10 |
| Matched ordinary | 74.25 | 64.11 | 60.52 | 66.30 | 10516 / 5114 / 242 | 75.00 | 73.81 |
| Founder + higher midpoint | 79.89 | 67.36 | 58.51 | 68.58 | 10993 / 4694 / 185 | 75.43 | 74.40 |
| Founder + original midpoint | 77.59 | 66.41 | 59.10 | 67.70 | 10810 / 4850 / 212 | 74.70 | 73.91 |
| KS07 mixed | 80.38 | 70.47 | 58.95 | 69.93 | 11224 / 4461 / 187 | 76.59 | 75.34 |
| KS08 mixed | 80.52 | 69.74 | 59.32 | 69.86 | 11206 / 4483 / 183 | 76.31 | 75.10 |
| KS06 specialist midpoint | 75.91 | 66.15 | 57.95 | 66.67 | 10647 / 5009 / 216 | 75.55 | 74.37 |
| KC08 student | 75.58 | 65.20 | 57.36 | 66.05 | 10533 / 5095 / 244 | 71.19 | 69.35 |
| KC05 | 70.72 | 59.86 | 56.89 | 62.49 | 9904 / 5717 / 251 | 73.54 | 70.43 |
| Founder | 71.52 | 60.22 | 56.46 | 62.73 | 9952 / 5661 / 259 | 72.15 | 69.22 |

## Where the rate change helped

The Bow gain was largest against the exact counter. On random Roll opponents the higher rates lost ground against the original rates and the lead over the founder midpoint disappeared. Even on this weaker slice the candidate still beat ordinary RL. Only a quarter of each target's starts use the exact counter. Treat these splits as diagnostics across many comparisons.

| Group | Starts | vs original | vs ordinary | vs own midpoint | vs founder |
|---|---:|---:|---:|---:|---:|
| roll | 5952 | −0.47 ± 1.21 | +7.52 ± 1.42 | +1.88 ± 1.24 | +10.25 ± 1.69 |
| roll/random | 4464 | −1.48 ± 1.28 | +5.37 ± 1.64 | −0.41 ± 1.45 | +7.52 ± 1.99 |
| roll/counter | 1488 | +2.55 ± 2.81 | +13.98 ± 3.07 | +8.77 ± 2.73 | +18.45 ± 3.51 |
| bow | 5952 | +2.11 ± 1.66 | +7.90 ± 1.76 | +4.65 ± 1.73 | +11.79 ± 1.69 |
| bow/random | 4464 | +0.81 ± 1.90 | +5.85 ± 1.99 | +4.04 ± 1.85 | +8.81 ± 1.84 |
| bow/counter | 1488 | +6.01 ± 2.81 | +14.05 ± 3.48 | +6.49 ± 3.37 | +20.73 ± 3.62 |
| other | 3968 | −1.22 ± 1.68 | −1.81 ± 1.96 | +0.20 ± 1.85 | +2.24 ± 1.69 |
| brawl | 1984 | +0.68 ± 2.37 | +2.52 ± 2.09 | +2.09 ± 2.39 | +5.37 ± 2.70 |
| brawl/all | 11904 | +1.37 ± 0.95 | +3.67 ± 1.03 | +3.07 ± 1.04 | +8.26 ± 1.16 |

Each slot order has 992 starts per target and 1,984 for Brawl. Higher minus original rates varied across the six rotations.

| Order | Roll | Bow | Brawl |
|---|---:|---:|---:|
| 0 | +0.71 ± 3.14 | +3.07 ± 3.60 | +0.68 ± 2.37 |
| 1 | −0.96 ± 3.04 | +4.28 ± 3.40 | +0.78 ± 2.17 |
| 2 | −0.50 ± 2.78 | +1.66 ± 3.71 | +3.33 ± 2.19 |
| 3 | −3.73 ± 3.32 | +3.63 ± 3.74 | +0.66 ± 2.56 |
| 4 | +1.06 ± 3.01 | +0.25 ± 3.11 | +3.18 ± 2.46 |
| 5 | +0.60 ± 2.93 | −0.25 ± 3.40 | −0.38 ± 2.21 |

### Other kits

The mean loss of 1.81 points against ordinary narrowly passed the two-point rule. The interval allows a larger loss. In the [registered split](KC_RETENTION.md), kits sharing no target abilities scored **−2.67 ± 2.37** against ordinary on 2,206 starts (DC −2.92 ± 3.38 on 1,130 and K2 −2.42 ± 3.16 on 1,076). Kits sharing at least one scored −0.74 ± 2.76 on 1,762. The paired difference was −1.94 ± 3.29. Excluding Brawl abilities too left 1,258 starts at −3.90 ± 3.12 against ordinary and −0.40 ± 2.99 against the founder.

The shortfall on kits without target abilities also appeared in KC15 and went the other way in [KC13](KC_RETENTION_RESULTS.md). The split cannot distinguish lost skills from extra learning by ordinary RL. Keep rehearsal and measure these groups separately in future tests.

## Timing

Each phase contributes to the difference across all assigned starts. The last column scores finishes from tick 6,960 as draws.

| Reference | Through 600 | 601–6,959 | From 6,960 | Late as draw |
|---|---:|---:|---:|---:|
| Original rates | +0.20 ± 0.51 | −0.05 ± 0.72 | −0.01 ± 0.37 | +0.15 ± 0.81 |
| Matched ordinary | +2.71 ± 0.62 | +1.59 ± 0.74 | +0.23 ± 0.46 | +4.31 ± 0.93 |
| Founder + higher midpoint | +1.45 ± 0.60 | +0.50 ± 0.70 | +0.29 ± 0.39 | +1.95 ± 0.86 |
| KS06 specialist midpoint | +2.10 ± 0.62 | +1.67 ± 0.72 | +0.39 ± 0.41 | +3.77 ± 0.90 |
| KC08 student | +2.35 ± 0.54 | +1.81 ± 0.69 | +0.63 ± 0.43 | +4.16 ± 0.80 |

## Verification and next test

Dec 15 2026 07:15:27–10:07:31 ET. Release 8beaaa8a, invocation `03a2194dcd4d4f449e5f455c48f213d6`. One native actor per seat, both reacting, no added delay, repeat four, FP32 at temperature one, no pickups. Registered CPU checks and independent reconstructions matched 13 parity checks, 1,232 batches, 3,968 worlds, 305,536 games, 4,708 score contrasts and 2,240 phase estimates with widths. A separate recount of 19,840 other-kit rows from five actors matched all 54 counts and 96 retention estimates with widths. Widths are 1.96 paired standard errors over 124 maps, conditional on the policies and two offline simulator rivals. The optimization comparison uses one training seed. No human evidence.

Reproduce with the [release commands](KC16.md#release) and [retention check](KC_RETENTION.md).

- Training T `7331e2516c05459793052f5ed131bf751e6a534892a8a8bdedf90dc42ec34e83`
- Plan P `ee28e2ca3a8e951a1563aa5dff1eac5762b3b66b51a256d69ad9f60d536d2874`
- Receipt R `fb37620a65baef0840d8387f9d12b47015188e0f960f7afba7adc4a6f5801496`
- Score S `c4e21134d27eb3cfe3352f4e3588c301696863dbe73b0dc0a4d13dc69f99b348`
- Phases `1250cb408dd0a89b42e64807364bd3079d38a74705230f297ad3f9829c1cccca`
- Retention `7c2d0a3d233915676358d00b5436c54f3642a33db426f3c856c2d5915478ad3e`

The [on-policy implementation study](https://arxiv.org/abs/2006.05990) and [CleanRL schedule](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py#L185-L190) distinguish choices such as rate magnitude and annealing. This experiment changed two constant rates together. The [Faynt release](https://x.com/coatol5/status/2110093868658205184) reports cross-character play in another game. None of these sources establishes a local gain.

Next use [KB18](KB18.md) to test whether an earlier Beam press after Roll helps on the counter, then isolate [timer sensitivity](KB18_READINESS.md). That study uses KS07 and different opponents. Any promising mechanism needs its own fresh random-opponent and retention tests before transfer to a new actor.
