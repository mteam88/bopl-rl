# KB08 · Slot order changed the opening much more than the early score

With Rock, Meteor and Dash, the mixed pilot opened with Dash in **575 of 992** games with Dash first, versus **95 of 992** with Dash last. Its change in early score was **+0.60 ± 2.31 percentage points**. Leave the policy unchanged. The next useful comparison holds the history fixed and changes one request.

[Protocol](KB08.md) · [Full report](kb08_report.json) · [Paired history plan](KB08_PREFIX.md) · [First differences](kb08_prefix.json) · [Exploratory angle counts](kb08_angles.json)

## Where the difference appeared

| Pilot | Dash slot | W / L / D / ongoing by tick 600 | Dash opened | Dash activated when contested |
|---|---|---|---:|---:|
| Mixed | First | 395 / 102 / 2 / 493 | 575 | 530 / 530 |
| Mixed | Middle | 365 / 103 / 1 / 523 | 356 | 345 / 717 |
| Mixed | Last | 392 / 111 / 4 / 485 | 95 | 0 / 622 |
| Ordinary | First | 365 / 127 / 1 / 499 | 464 | 454 / 454 |
| Ordinary | Middle | 318 / 132 / 2 / 540 | 372 | 365 / 603 |
| Ordinary | Last | 397 / 112 / 2 / 481 | 109 | 0 / 508 |

Every row has 992 starts. Moving Dash from last to first changed its opening frequency by +48.39 ± 5.01 points for mixed and +35.79 ± 4.42 for ordinary. The ordinary early score changed −2.37 ± 2.58. Widths are 1.96 paired standard errors across 124 maps. Early score is 50 × (wins − losses) / starts. Of 5,952 openings, 3,021 were still in progress. Neither a full-game advantage nor a reliable early benefit follows from these scores.

In the first window with a single activation and at least two pressed abilities showing ready, the earliest such slot activated in **2,087/2,087** mixed cases and **1,810/1,810** ordinary cases. These counts include held buttons. They exclude one multiple activation for ordinary and 496 mixed and 814 ordinary openings without an activation. On mixed, the contested Dash openings contributed +53.43 ± 4.72 points of the net +48.39. Outside contests, Dash opened 45 vs 95 times. The set of contests changes with the order.

## Why matching the map did not isolate the cause

On decision zero, mixed requested Dash just 2 vs 12 times in the first and last orders, ordinary 0 vs 9. In every matched pair, some input differed by the time either pilot first activated an ability or the comparison ended.

| First different input | Mixed pairs | Ordinary pairs |
|---|---:|---:|
| Pilot alone | 615 | 637 |
| Rival alone | 297 | 281 |
| Both | 80 | 74 |

An exploratory recount found that only angles differed on that first mismatch in 825/992 mixed and 824/992 ordinary pairs. The median first difference was decision index 1 for each. Only 10 pairs per pilot differed in pilot ability requests at that point, always alongside another change. The order comparison mixes input changes from both policies with the simulator's treatment of simultaneous requests.

An exploratory support count on the 2,976 mixed starts found 1,291 opportunities by decision 74 inclusive. Before any activation, require the assigned IDs, hold index zero, both Dash and at least one other ability pressed and timer-ready, and legal single buttons for both with jump preserved. Take the earliest eligible non-Dash slot. Counts by permutation were 109, 116, 112, 125, 101, 97 against DC and 104, 119, 101, 126, 86, 95 against R2. A separate vectorized recount agreed on all 12 counts. Test the original against each single choice on identical histories with both players reacting afterward. Use fresh seeds for a full-game test.

## Receipts

Local offline simulator. Release bb8ee18e ran 09:18:40–09:23:42 ET on Dec 14, 2026, invocation `dc7abbf4589f4b08aedbb05c6c482b2e`. Secondary plan ec41e65c and reader 8abdbde6 preceded closure. Native replay reproduced all 24 tapes. Independent checks agreed on assignments, all 28 group records, 16 contrasts, first differences and angle counts. Replay did not regenerate the sampled logits. Use the CPU environment in KB08.

```sh
d=train/research/kit_cycle
P=7e89cf8966f963e4802f7c00b9e4f5ea6d3e81ef8af4775544f839f53c6adcf0
C=c61c13a3df7198e67bd0a3465aa557d43053576036fd8540a66b7adb738c6095
python -B "$d/kb08.py" verify "$P" "$C"
python -B "$d/check_kb08.py" "$P" "$C"
python -B "$d/kb08_prefix.py" "$P" "$C"
python -B "$d/kb08_angles.py" "$P" "$C"
```
