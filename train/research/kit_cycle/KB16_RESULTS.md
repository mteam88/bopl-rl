# KB16 · Omitting Roll delayed wins and failed to improve final score

**Reject omission.** Removing one natural Roll press changed final score by **−0.74 ± 1.25 percentage points** over 2,976 fresh paired starts. The interval includes zero and the rival means differ in sign. Neither the case for omission nor the stronger claim that keeping the press improves final score met its [registered test](KB16.md). Leave the actor unchanged.

[Full report](kb16_report.json) · [Post hoc timing](kb16_timing.json)

## The first request mattered for timing

KS07 mixed made its first eligible combination on 927 starts. Clearing only Roll eliminated all 927 immediate Roll activations. Neither companion ability activated immediately in either arm. Both games remained live at the next decision on all 927 edits. Roll requests on that decision fell from 504 to 263. Within four decisions 496 of the 927 omitted starts activated Roll anyway, down 14.48 ± 3.06 per 100 assigned starts. This measures activations, with no claim about a completed dash.

| Group | Assigned | Edits | Roll within four after omission | Through tick 600, pp | Terminal, pp |
|---|---:|---:|---:|---:|---:|
| All | 2,976 | 927 | 496 | −1.78 ± 0.95 | −0.74 ± 1.25 |
| DC01 broad 12881 | 1,488 | 491 | 253 | −0.94 ± 1.26 | −1.51 ± 2.08 |
| R2 | 1,488 | 436 | 243 | −2.62 ± 1.15 | +0.03 ± 1.39 |
| Roll / Beam / Platform | 496 | 151 | 90 | −1.41 ± 1.54 | −0.81 ± 2.82 |
| Roll / Platform / Beam | 496 | 189 | 121 | −1.92 ± 1.43 | −0.91 ± 3.15 |
| Beam / Roll / Platform | 496 | 123 | 55 | −1.01 ± 1.39 | −0.10 ± 2.09 |
| Beam / Platform / Roll | 496 | 103 | 49 | −1.61 ± 1.37 | −2.32 ± 2.07 |
| Platform / Roll / Beam | 496 | 207 | 108 | −1.61 ± 1.73 | +0.50 ± 3.00 |
| Platform / Beam / Roll | 496 | 154 | 73 | −3.12 ± 1.65 | −0.81 ± 2.98 |
| Seat 0 | 1,488 | 462 | 227 | −1.38 ± 1.14 | −0.64 ± 1.80 |
| Seat 1 | 1,488 | 465 | 269 | −2.18 ± 1.33 | −0.84 ± 1.48 |

Original play won 2,243, lost 653 and drew 80. Omission won 2,223, lost 677 and drew 76. No timeouts. Among edits, 141 improved, 162 worsened and 624 tied. All 2,049 unedited pairs matched. Scoring finishes from tick 6,960 as draws gave −0.96 ± 1.17 points. The 538 edits with jump initially pressed contributed −0.27 ± 1.09, the other 389 contributed −0.47 ± 0.57, each over all 2,976 assigned starts. Jump was never varied.

## Where did the early wins go?

**Post hoc.** Wins through tick 600 fell from 407 to 303. Of those 407 original wins, omission still won 243 by tick 600 and 115 later, lost 44 and drew five. In the reverse direction, of 303 early omission wins, the original won 243 early and 41 later, lost 14 and drew five. Thus 74 of the net 104 fewer early wins were changes of timing within eventual wins. The other 30 corresponded to changed outcomes, net of reverse transitions. Early losses also increased from 78 to 80.

| Contribution in points | All | DC | R2 |
|---|---:|---:|---:|
| Through 600, same final outcome | −1.16 ± 0.66 | −0.20 ± 0.63 | −2.12 ± 1.05 |
| Through 600, different final outcome | −0.62 ± 0.51 | −0.74 ± 0.86 | −0.50 ± 0.48 |
| From 601, all outcomes | +1.04 ± 1.07 | −0.57 ± 1.69 | +2.65 ± 1.55 |

All contributions use the assigned denominator, scoring each finish as +50, 0 or −50 before paired subtraction. Against R2 the later contribution offset the early deficit. The split by eventual outcome uses both futures and cannot guide the bot during play. Keep full-game scoring for new tactical tests.

## Verification

Dec 15 2026, 05:54:05–06:58:24 ET, release ce835a43, invocation `a70cc296668843328cb6d863f84d33b4`. Native replay, independent checker and separate raw recount agreed on all 24 archives, 5,952 games and 99 estimates and widths. Two synthetic tests and a separate independent recount checked the timing analysis. Widths are 1.96 paired standard errors across 124 maps, conditional on these policies and the fixed opposing kit. Both seats reacted at D0 repeat four with one native actor each. Offline simulator only.

Use the [registered checks](KB16.md#release) and then run [kb16_timing.py](kb16_timing.py) in the same CPU environment.

- P `f9a457bf4b66d1c2cbce97c7ae528bdeaea9365b459fe596b0a23f6a37617798`
- C `e7a22f5c57115f67869fc92cf5da45a8049e6039917d19985f5ddd7ff98aa388`
- S `546a8e8979e401f81f21f09596d7197e1bd4fffd798054e213788114f9d39c18`
- Timing `155e6934be70c7bf53590b95ca794e5277940093fe9ade42da537a4ff4421962`
