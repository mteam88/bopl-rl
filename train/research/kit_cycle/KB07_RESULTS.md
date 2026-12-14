# KB07 · Pointing at the opponent on release did not improve game score

The KC08 student played 2,976 paired starts with Bow, Mjolnir and Drill. On the first qualifying natural Bow release, one four-tick change pointed directly at the observed opponent. The change in full-game score was **−0.08 ± 1.65 percentage points**. Keep the student's release decision. The interval still allows small gains or losses. This test cannot establish the value of leading a moving opponent, delaying a cast or learning a different aim policy.

[Protocol](KB07.md) · [All 11 groups](kb07_report.json) · [Secondary plan](KB07_FOLLOW.md) · [History and timing results](kb07_follow.json)

| Arm | Wins / losses / draws | Wins / losses through 600 | Arrows / lethal hits |
|---|---:|---:|---:|
| Original | 2,000 / 954 / 22 | 912 / 426 | 5,959 / 170 |
| Direct bearing | 1,997 / 956 / 23 | 914 / 422 | 5,945 / 201 |

No timeouts. Against DC01 broad 12881 the effect was −0.37 ± 2.49 points and against R2 it was +0.20 ± 1.97, each over 1,488 paired starts. The early contribution was +0.10 ± 1.17 pooled. Recoding endings at or after tick 6,960 as draws gave −0.15 ± 1.61. Widths are 1.96 paired standard errors across 124 maps, with two fixed rivals and a single frozen actor. Wins score one and draws half. These are offline simulator measurements.

## Where the effect came from

In 988 starts the Bow slot did not activate by decision 148. Five games ended before release, two had no observed direction and 27 already matched the target bin. These 1,022 pairs reproduced exactly. Of 1,954 edited pairs, 304 improved, 301 worsened and 1,349 tied. The changed arm lost five half-points overall because transitions involving draws differ in size from win-loss reversals.

In the 24 ticks from release, both arms fired 1,931 arrows, including 1,841 in the decision immediately after release. Lethal arrow hits went from 45 to 48. There were 44 wins, 24 losses and one draw in those windows originally, versus 49 wins, 26 losses and one draw after the edit. Local score contribution changed **+0.05 ± 0.24 points** across all starts. The remaining difference in full-game hit totals lies outside this window. Telemetry combines bodies and cannot attribute a hit to a particular shot. Recoil and subsequent inputs can also change.

| Pre-edit partition | Edits | Local contribution, pp | Terminal contribution, pp |
|---|---:|---:|---:|
| Earlier verified Drill | 477 | −0.08 ± 0.18 | +0.60 ± 0.82 |
| Other histories | 1,477 | +0.13 ± 0.15 | −0.69 ± 1.35 |
| Direction within 45° | 1,036 | +0.05 ± 0.16 | −0.10 ± 1.13 |
| Above 45° through 90° | 505 | −0.03 ± 0.10 | +0.17 ± 0.82 |
| Above 90° | 411 | +0.02 ± 0.13 | −0.17 ± 0.70 |
| Neutral input | 2 | +0.02 ± 0.03 | +0.02 ± 0.03 |

Each partition uses all 2,976 starts as denominator. Earlier Drill includes any earlier identifiable single activation. It preceded 26 of the original 45 local lethal hits despite accounting for only 477 edits. Those histories were selected by play. Distance and movement at release could explain this concentration. The change in effect with Drill earlier in the assigned order versus Bow earlier was +1.31 ± 3.14 points, with 1,488 starts on each side. No subgroup warrants an override.

## Receipts

Service bopl-kb07 ran Dec 14 2026 08:15:19–09:10:38 ET, invocation `a9e8fda81dcc4550b471bb759567d293`, release 211f976f. Secondary plan c5fe0aff and reader 520f3db1 preceded closure. Both CPU checks and independent raw reviews agreed on 24 archives, 5,952 games, all 11 primary groups, both secondary partitions and slot contrasts. Native replay reproduced packets, observed target directions, telemetry and outcomes. It did not regenerate the policy's random draws.

Use the artifact venv on CPU 5 nice 19, one thread, CUDA hidden, TF32 disabled and no inherited BOPL variables.

```sh
d=train/research/kit_cycle
P=6497aed4551611e663022e9fb226f6d8e91ad8809242eb5122fcf51d1657745d
C=e92614a68520dd844d9e244a37284f52967d144049ec311c3391a0b1295b11aa
python -B "$d/kb07.py" verify "$P" "$C"
python -B "$d/check_kb07.py" "$P" "$C"
python -B "$d/kb07_follow.py" "$P" "$C"
```

Report SHA-256 `b84ef802e422c47b9937fa409d65d469f4333b8a4d061525adec389bef19fd14`. Secondary SHA-256 `df29a5d16b53a772d6584983a65981dec5ee855171845f1b9e11d1ebe5a642f7`.

## Exploratory release geometry

[Plan](KB07_GEOMETRY.md) · [All 20 cells](kb07_geometry.json). Both synthetic tests and an independent source review passed. Replaying the original 12 batches reproduced the opening packets, bearings, active flags and outcomes through 600. Use `kb07_geometry.py P C` in the same CPU environment.

Releases after earlier Drill were closer to the opponent. Median separation was 8.78 simulator units versus 12.65 in the other histories. The nearest fifth of releases accounted for 39 of 45 local lethal hits in 391 of 1,954 windows. The farther half had zero in 977. The short observation window itself favors close shots.

Earlier Drill had 26 hits in 477 windows versus 19 in 1,477. Standardizing to the same mix of distance deciles and closing speed signs reduced the gap from 4.16 to 1.87 hits per 100 windows. All 20 cells had both histories. Leaving out one map at a time gave gaps from 1.55 to 2.08, a sensitivity check only. With 45 events and selected trajectories, the remainder does not establish a benefit from using Drill. Check approach and distance on fresh releases before testing changes to timing.
