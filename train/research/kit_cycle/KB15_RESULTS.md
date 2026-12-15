# KB15 · The extra buttons helped sustain Roll. Removing them failed the score test

**Reject removal.** Taking away Beam and Platform presses once when the bot chose Roll changed final score by **−0.54 ± 0.70 percentage points** across 2,976 matched starts. Both rival means were negative. The interval includes zero, so the experiment also falls short of establishing a score benefit from keeping the buttons. Leave the actor unchanged.

[Design](KB15.md) · [All outcomes, timeouts and actions](kb15_report.json) · [Initial button analysis](KB15_JUMP.md) · [All secondary estimates](kb15_jump.json)

## What changed

The bot made 898 eligible opening choices. Neither extra ability was ready at the start. All 898 activated Roll in both arms and all 898 pilot activation vectors matched in that window. Both games remained live for the next decision in every pair. **Four consecutive Roll requests fell from 472 to 398**, a decline in all six orders. This supports the [history cue](KB14_BUTTONS_RESULTS.md) in actual reactive play. An uninterrupted request does not prove a completed dash.

| On eligible edits | Original | Stripped | Change per 100 assigned starts |
|---|---:|---:|---:|
| Roll activated | 898 | 898 | 0.00 ± 0.00 |
| Requested at least twice | 517 | 427 | −3.02 ± 0.96 |
| Requested at least four times | 472 | 398 | −2.49 ± 0.96 |
| Jump off then on | 335 | 290 | −1.51 ± 0.80 |

Base won 2,285, lost 620 and drew 71. Stripped won 2,267, lost 634 and drew 75. Neither arm had a timeout. Of the edits, 53 improved the outcome, 65 worsened it and 780 tied. All 2,078 unedited pairs matched. Finishes through tick 600 contributed −0.12 ± 0.27 points and counting finishes from tick 6,960 as draws gave −0.52 ± 0.57. The score denominator includes all assigned pairs, with draws scoring half.

| Group | Assigned | Edited | Four consecutive, original → stripped | Final score change |
|---|---:|---:|---:|---:|
| DC01 broad 12881 | 1,488 | 494 | 256 → 210 | −0.87 ± 1.14 |
| R2 | 1,488 | 404 | 216 → 188 | −0.20 ± 0.71 |
| Roll / Beam / Platform | 496 | 140 | 71 → 60 | +0.20 ± 1.92 |
| Roll / Platform / Beam | 496 | 179 | 94 → 87 | −0.30 ± 1.57 |
| Beam / Roll / Platform | 496 | 125 | 58 → 51 | −0.60 ± 1.34 |
| Beam / Platform / Roll | 496 | 95 | 34 → 31 | −0.50 ± 1.33 |
| Platform / Roll / Beam | 496 | 209 | 132 → 99 | −0.91 ± 1.89 |
| Platform / Beam / Roll | 496 | 150 | 83 → 70 | −1.11 ± 1.75 |
| Seat 0 | 1,488 | 457 | 248 → 202 | −1.28 ± 1.05 |
| Seat 1 | 1,488 | 441 | 224 → 196 | +0.20 ± 1.00 |

## The jump button marked where the effect was strongest

The [exploratory split](KB15_JUMP.md) was fixed before closure. These changes use **100 edited starts in each group** as the unit. The bot had already sampled jump or no jump when the edit occurred. With jump pressed at the start, stripping the other abilities reduced four-decision Roll runs by 12.39 points. With jump off, the reduction was 1.72 points. The difference was **−10.67 ± 5.27**, DC −14.64 ± 6.70 and R2 −5.84 ± 6.14. The terminal interaction was uncertain. Jump itself was never varied and these groups can differ in order, movement, history and map.

| Original sample | Edits / maps | At least two | At least four | Score |
|---|---:|---:|---:|---:|
| Jump off | 349 / 67 | −0.29 ± 2.33 | −1.72 ± 1.50 | −3.15 ± 4.25 |
| Jump on | 549 / 91 | −16.21 ± 4.95 | −12.39 ± 5.00 | −0.91 ± 2.65 |
| On minus off | | −15.92 ± 5.52 | −10.67 ± 5.27 | +2.24 ± 5.05 |
| One extra ability | 312 / 83 | −17.63 ± 6.50 | −15.06 ± 6.45 | −0.80 ± 3.91 |
| Both extra abilities | 586 / 98 | −5.97 ± 2.27 | −4.61 ± 2.30 | −2.30 ± 2.78 |
| Both minus one | | +11.66 ± 6.34 | +10.46 ± 6.15 | −1.50 ± 4.79 |

Next check on these closed recordings whether changing only the displayed history of the companion presses reproduces the observed difference in next Roll requests while keeping the incoming memory and current state fixed. Distinguish previous jump history from differences in the starting situations before proposing a new action edit.

## Verification

Dec 15 2026, 02:52:56–03:53:47 ET, release a623376b, invocation `96485650ff704abaa8e188fa1174af87`. One native actor per seat, both reacting with zero added delay and repeat four. The action intervention is a diagnostic only. Native replay, the independent checker and a separate raw reconstruction agreed on all 24 archives, 5,952 games and 77 estimates and widths. The secondary reader passed three synthetic tests and a separate recount matched all 54 estimates and widths. Widths are 1.96 paired standard errors across 124 map clusters, conditional on fixed policies. No human inference.

Run the [registered checks](KB15.md#release) then [kb15_jump.py](kb15_jump.py) P C S on CPU 5 after independent review. SHA-256 values follow.

- P `11ddba3681d90730fbb9c169603c36f5551efa2a4c9dfac5beacfaa1ac351afc`
- C `7faaddfe26774febe2fabec48f144c9dba8c28fa46b36c6e0c4898a97957b8b9`
- S `55f669c48b227decdf8617545af4d70d03308f8dfdf7f51a9a9ee7f2400cada2`
- Secondary `7f01b202e8b5fa14820a4b59239b867ac7b4bf61bf6b56cbdb4880338143fd44`
