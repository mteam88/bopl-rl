# KB18 · Pressing Beam at first readiness did not improve score

**Reject the edit.** Adding Beam once after a natural Roll triggered Beam on **382 of 382** edits. Final score changed **−0.49 ± 0.66 percentage points** over all 2,976 assigned pairs. Both rival means were negative. The interval includes zero and leaves little room for a substantial average gain on this panel. Keep native play.

[Protocol](KB18.md) · [All counts and estimates](kb18_report.json) · [Separate readiness question](KB18_READINESS.md)

## What changed

The KS07 mixed bot faced Grenade / Dash / Missile. The intervention preserved Roll, jump, aim, hold and recurrent state and added only the Beam request when the bot sampled no ability. All 382 pairs remained live at the next decision. Jump was pressed on 92 edits. All 382 immediate activation vectors differed. The other 2,594 pairs matched exactly.

Among the 382 edited openings, original play activated Beam immediately on zero, through offset +3 on 53, through +15 on 108 and through tick 600 on 199. The edited arm reached 382 in every window. Differences per 100 assigned starts were +12.84 ± 2.45, +11.06 ± 2.26, +9.21 ± 1.94 and +6.15 ± 1.36 respectively. Each offset includes the first ready decision and may extend beyond tick 600.

The table counts original Beam activations by tick 600 among the edited pairs. All changes use the full assigned denominator. The early score counts finishes through tick 600 and treats other starts as draws.

| Group | Assigned | Edits | Original Beam | Beam change per 100 | Early score, pp | Final score, pp |
|---|---:|---:|---:|---:|---:|---:|
| All | 2976 | 382 | 199 | +6.15 ± 1.36 | −0.60 ± 0.31 | −0.49 ± 0.66 |
| DC01 broad 12881 | 1488 | 238 | 124 | +7.66 ± 1.91 | −0.77 ± 0.50 | −0.81 ± 1.18 |
| R2 | 1488 | 144 | 75 | +4.64 ± 1.55 | −0.44 ± 0.32 | −0.17 ± 0.55 |
| Roll / Beam / Platform | 496 | 64 | 46 | +3.63 ± 1.65 | −0.91 ± 0.80 | −2.02 ± 2.05 |
| Roll / Platform / Beam | 496 | 72 | 28 | +8.87 ± 2.82 | −0.40 ± 0.68 | +0.30 ± 1.97 |
| Beam / Roll / Platform | 496 | 40 | 25 | +3.02 ± 1.44 | −0.81 ± 0.73 | −1.41 ± 1.29 |
| Beam / Platform / Roll | 496 | 41 | 29 | +2.42 ± 1.31 | −0.40 ± 0.68 | +0.40 ± 1.46 |
| Platform / Roll / Beam | 496 | 100 | 38 | +12.50 ± 3.44 | −0.30 ± 0.66 | +0.50 ± 2.01 |
| Platform / Beam / Roll | 496 | 65 | 33 | +6.45 ± 2.30 | −0.81 ± 0.67 | −0.71 ± 1.59 |
| Seat 0 | 1488 | 207 | 106 | +6.79 ± 2.03 | −0.64 ± 0.39 | −0.24 ± 1.00 |
| Seat 1 | 1488 | 175 | 93 | +5.51 ± 1.59 | −0.57 ± 0.44 | −0.74 ± 0.97 |

Original play won 2,228, lost 681 and drew 67. Earlier Beam won 2,213, lost 695 and drew 68. Neither arm timed out. Of the 382 edits, 59 improved, 79 worsened and 244 tied. Wins through tick 600 fell from 424 to 390 and losses rose from 99 to 101. Scoring finishes from tick 6,960 onward as draws gave −0.44 ± 0.66 points.

The original bot often activated Beam later. Earlier activation alone was insufficient on these starts. This comparison cannot tell whether changing aim or timing together would help. Test the bot's sensitivity to the visible timer fields separately on the same recorded openings. No forced action or training label advances.

## Verification

Dec 15 2026 09:22:01–10:19:52 ET, release 537e06dd, invocation `91f2f75b803c4ca08c8c199676ae3b43`. Both registered CPU checks and independent raw reconstruction matched 24 archives, 5,952 games, 353 counts and 77 estimates with widths across 11 groups. One native actor per seat, both reacting with zero added delay, repeat four, FP32, temperature one, no pickups. Widths are 1.96 paired standard errors across 124 maps, conditional on the policies and opposing kit. Offline simulator only. No evidence about people.

Use the [release checks](KB18.md#release) with these SHA-256 values.

- Plan P `eaedd435d1ef8d2cc2e63fcd1388e1bc433f537dfb7b0cb43783c8366523bc50`
- Closure C `5d006e6c76d2d5cc143b6bc5a67ecb5046797da3f417f470126e9b0c3eca971d`
- Report S `9ad90cc6904c06d1850b1f1a770a71274ab9d129883bb2d1ecfedc9d7d46c535`
