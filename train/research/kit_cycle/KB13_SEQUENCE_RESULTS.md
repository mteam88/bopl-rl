# KB13 · Earlier exposure reversed the average Roll response

**When the bot saw the counter kit mattered.** At decision 31, substituting Grenade / Dash / Missile for random opposing ability fields raised the probability of requesting Roll by **2.33 ± 1.14 percentage points** with the original memory fixed. Showing the same fields from the start instead gave **−1.07 ± 1.03 points**. The paired shift was **−3.40 ± 0.96 points**, negative on both rivals. All 2,808 ready pairs and 2,078 pairs without a prior rival activation passed the extra check of every frame.

The paired shift is clearer than the sign of the final estimate. The estimate with the entire sequence barely excluded zero in the pooled data and included zero against DC. It depended on which trajectory we kept. With the random game's other inputs it was −2.27 ± 1.34, versus +0.13 ± 1.24 with the counter game's inputs. The original games differed by −2.48 ± 1.39. Earlier opposing cues help explain why a last-moment substitution was misleading. They leave part of the observed difference unexplained.

## What changed in the query?

The [separate plan](KB13_SEQUENCE.md) used the same KS07 mixed games as the [single-decision check](KB13_HISTORY_RESULTS.md). The original two policies reacted at D0 repeat four. The check replayed the actual opening of both games and retained each trajectory's original movements, geometry, other inputs and actions. On each trajectory it recomputed the bot's memory from reset, substituting only the opposing ability fields from the other game at decisions 0–30. It then queried both versions of those fields at decision 31. No alternate action entered the simulator.

All entries are percentage points of Roll request probability, counter minus random, with ±1.96 paired standard errors clustered over 124 maps. At decision 31 both games had to be live with Roll ready, all buttons legal and no earlier pilot ability request. Opposing IDs had to match the assigned slots in every frame. Quiet additionally requires no earlier rival activation in either opening. Rivals could still move and press buttons.

* Natural compares the two original histories. Current changes only the present opposing ability fields. Sequence changes the same fields from the start, averaging over the two recorded backgrounds.
* Earlier is sequence minus current, paired within starts. It holds the current kit at counter on random backgrounds and random on counter backgrounds. Remainder is natural minus sequence. It includes other observations throughout the opening and interactions. Neither difference isolates the full role of memory.

| Subset | Rival | Pairs / maps | Natural | Current | Sequence | Earlier | Remainder |
|---|---|---:|---:|---:|---:|---:|---:|
| ready | all | 2,808 / 124 | −2.48 ± 1.39 | +2.33 ± 1.14 | −1.07 ± 1.03 | −3.40 ± 0.96 | −1.42 ± 0.89 |
| ready | dc | 1,379 / 124 | −2.72 ± 1.99 | +2.82 ± 1.58 | −1.14 ± 1.58 | −3.96 ± 1.33 | −1.58 ± 1.24 |
| ready | r2 | 1,429 / 124 | −2.26 ± 1.71 | +1.86 ± 1.20 | −1.00 ± 0.99 | −2.86 ± 1.02 | −1.26 ± 1.09 |
| quiet | all | 2,078 / 124 | −2.69 ± 1.59 | +2.17 ± 1.41 | −1.67 ± 1.27 | −3.84 ± 1.20 | −1.02 ± 0.95 |
| quiet | dc | 1,084 / 113 | −3.23 ± 2.23 | +2.36 ± 1.80 | −2.04 ± 1.85 | −4.41 ± 1.53 | −1.19 ± 1.24 |
| quiet | r2 | 994 / 106 | −2.09 ± 2.02 | +1.97 ± 1.57 | −1.26 ± 1.15 | −3.22 ± 1.34 | −0.83 ± 1.35 |

The next table separates the sequence comparison by background. The interaction asks how much earlier exposure to counter fields changes the immediate response to them. The last column gives excluded pairs zero contribution over all 2,976 starts or 1,488 per rival.

| Subset | Rival | Pairs / maps | Random background | Counter background | Earlier × current | Sequence per start |
|---|---|---:|---:|---:|---:|---:|
| ready | all | 2,808 / 124 | −2.27 ± 1.34 | +0.13 ± 1.24 | −3.94 ± 1.39 | −1.01 ± 0.98 |
| ready | dc | 1,379 / 124 | −1.67 ± 2.03 | −0.60 ± 1.85 | −4.32 ± 2.02 | −1.06 ± 1.47 |
| ready | r2 | 1,429 / 124 | −2.83 ± 1.66 | +0.84 ± 1.06 | −3.58 ± 1.62 | −0.96 ± 0.95 |
| quiet | all | 2,078 / 124 | −3.01 ± 1.63 | −0.32 ± 1.52 | −3.55 ± 1.67 | −1.16 ± 0.89 |
| quiet | dc | 1,084 / 113 | −2.94 ± 2.26 | −1.14 ± 2.22 | −3.95 ± 2.29 | −1.49 ± 1.35 |
| quiet | r2 | 994 / 106 | −3.09 ± 1.97 | +0.57 ± 1.33 | −3.11 ± 1.78 | −0.84 ± 0.77 |

## Decision

Preserve the original policy. These are exploratory queries on reused games. The altered cues can contradict the recorded actions and entities. A negative interaction means earlier counter cues reduced the immediate response to the counter fields. It cannot show that waiting improved score or explain every opening with no request by tick 600. The [registered early score comparison](KB13_RESULTS.md) failed. No activation, fresh-game strength or human claim.

For a direct test of timing, preregister a fresh paired simulator comparison on the actual counter. After the unmodified prefix, compare adding one Roll request at first strict readiness to leaving play alone. Keep both policies reacting, measure actual activations, use terminal score over all assigned starts, and include both rivals and all orders. This would test the value of the edit. The source of any delay would remain open. No automatic release or change to KC14.

## Reproduction

Plan 7fc2aa4c, implementation bfa0355a. Both new tests and the six earlier synthetic tests passed. The guarded CPU replay reproduced the original 24 tape prefixes, live pilot packets and natural logits and states. Independent reconstruction matched all 11,232 overlapping probabilities exactly and all 54 estimates and widths within 2e−15 points. A separate native replay of R2 order 5 matched 1,872 probabilities within 2e−16 on 234 ready pairs, 169 without earlier rival activation.

Use the [earlier replay](KB13_HISTORY_RESULTS.md#decision-and-receipts) and its CPU environment. Run `kb13_sequence.py replay PRIOR_DIR /tmp/FRESH/sequence`, hash complete.json externally as S after clean exit, then `kb13_sequence.py score /tmp/FRESH/sequence S` to stdout. P, C, prior replay H and both source hashes are pinned in the implementation.

- [Replay and reader](kb13_sequence.py) SHA-256 `31d1956ef3750712fd6c76f3884a156c5d79fdfb75118dd8a65fab566c2a06a4`
- Sequence manifest S `838c071f032b987c84e74d7c8cf3eca2e7cc4a5679369ffc14cf3d22e894004a`
- [Full report](kb13_sequence.json) SHA-256 `14e026abf64fd21fed90de00da5c69c0e28aa3ebf721cd2513f3b92463b2d9d5`
