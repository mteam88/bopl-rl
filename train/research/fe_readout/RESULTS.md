# FE01 · one privileged correction accounts for most of the observed gain

December 12, 2026 · [plan](../first_effect/PLAN.md) · [independent readout](verified.json). This is a decomposition of **previously studied T01 development deals**, not a new confirmation or a test of what can be recognized from legal inputs. The first trigger is **not** necessarily an opening move.

| Policy | W / L / D | Score | Late / sudden | Timeouts | Overflow games | Mean ticks |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 554 / 670 / 56 | 45.47% | 442 | 24 | 18 | 3,933 |
| First uniform | 589 / 634 / 57 | 48.24% | 458 | 24 | 17 | 4,085 |
| Repeated uniform | 588 / 635 / 57 | 48.16% | 460 | 24 | 20 | 4,122 |
| First ranked | 610 / 611 / 59 | 49.96% | 465 | 24 | 19 | 4,138 |
| Repeated ranked | 618 / 599 / 63 | 50.74% | 488 | 26 | 19 | 4,258 |

1,280 matched groups, 80 maps, draws half. Late and sudden counts agree here. Differences in score points, descriptive 95% whole-map bootstrap intervals (20,000 shared draws):

- Ranked vs raw **+5.27 [3.05, 7.62]** = first **+4.49 [2.34, 6.68]** plus subsequent **+0.78 [−0.78, 2.30]**. First minus subsequent **+3.71 [0.74, 6.72]**. First ranked vs raw +3.20 generalist / +5.78 stress, +4.69 / +4.30 by seat, +4.10 treating late or sudden games as draws.
- Uniform vs raw +2.70 [0.78, 4.65] = first +2.77 [0.59, 5.00] plus subsequent −0.08 [−1.52, 1.37]. Even the uniform policy benefits from a **privileged trigger**. It samples from all alternatives, not just the forecast-safe ones.
- Ranked vs uniform +2.58 [1.21, 4.02] = first +1.72 [0.70, 2.77] plus subsequent contrast +0.86 [−0.43, 2.19]. First minus subsequent ranking advantage +0.86 [−1.02, 2.77]. No clear localization of the ranking effect.

At the 540 common triggers, raw lost within 24 ticks 128 times. The first ranked switch averted 101 of those losses and introduced 21, versus 71 and 52 for first uniform. Delay alone can avert a window loss. Over the full games, first ranked flipped 116 raw losses to wins but also 59 wins to losses. Repeated ranked flipped another 49 losses to wins and 40 wins to losses relative to first ranked. The small net repeat effect is **not** equivalence or evidence that later choices don't matter.

The hard part remains detecting rare, useful intervention opportunities **without** hidden state or future randomness. Don't train on selected roots alone or size a deployment win from this development estimate. Any future student must survive ordinary-state false positives in reactive games on fresh starts.

Invocation `8c5c2cde8bcc45448ff036e90e69f8b7`, success, 1,728.95 CPU seconds through final group. Journal seal = receipt SHA-256 `15b86e85421c168c51edf678d113e03245fd3f4b73004c16816bb72d909821a4`. Both verifiers agree, including 16 controls and 381 distinct missing paths (90 ranked only, 208 shared, 83 uniform only). Original verifier stdout SHA-256 `a0d9fbba3655a9993ed5549a32cf8abbea1a557e8dc87088d50813ed76df2eea`.
