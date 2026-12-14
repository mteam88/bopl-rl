# KC06 · the nine-teacher student held up after swapping buttons

**Keep the broad teacher as the benchmark.** On the same 1,488 starts the student earned 990 points, the initial weight blend 987 and the individual broad teacher 1,002.5. The primary difference is three points or +0.20 ± 2.40 percentage points. Distillation did not earn a clear win.

[Training](ANCHOR.md) · [Training receipt](anchor.json) · [Evaluation design](CROSS.md) · [Full results](cross.json) · [Independent verifier](check_cross.py)

| Actor | Original slots | Two swapped | Other kits | Equal weight | Student minus actor, pp |
|---|---:|---:|---:|---:|---:|
| KC05 student | 71.07% | 72.48% | 56.05% | 66.53% | — |
| Initial blend | 70.56% | 72.78% | 55.65% | 66.33% | +0.20 ± 2.40 |
| KS02 ordinary | 70.36% | 67.64% | 54.64% | 64.21% | +2.32 ± 2.85 |
| KC03 student | 71.98% | 67.64% | 55.65% | 65.09% | +1.44 ± 3.00 |
| BR01 27579 | 71.67% | 71.47% | 58.97% | 67.37% | −0.84 ± 2.83 |
| Mean of six BR01 policies | 73.89% | 72.08% | 56.25% | 67.41% | −0.87 ± 2.96 |
| Original 142B | 62.40% | 66.94% | 52.72% | 60.69% | +5.85 ± 2.77 |

Each track has 496 games per pilot across 124 maps and two fixed opponents. 10,416 games in all, both seats, zero observation delay, repeat four. Student W/L/D was 983/491/14 with one timeout. The late-as-draw score is 66.80% vs 67.04% for the blend. Half-widths are 1.96 map-clustered standard errors. They exclude training variability, selection and new opponent uncertainty. The KS02 ordinary actor matched the second cycle's RL work. KC05 reused much more historical compute.

**Order.** In each matched pair the original and swap used the same world, opponent kit, seat and random seed. KC05 gained 1.41 ± 4.88 pp from the swap, while KC03 lost 4.33 ± 5.20. The difference of these changes is +5.75 ± 6.55. The swap-only gain over KC03 is +4.84 ± 4.72. This encouraging split gives no clear order interaction, and the cheap blend did just as well. A transposition can change which ability activates first. The film group went from 68.55% to 71.57%, Brawl from 73.59% to 73.39%.

**Breadth.** Against DC01 G12881, KC05 scored 56.59%, −1.41 pp vs blend. Against R2 it scored 76.48%, +1.81 pp. On unrelated kits KC05 trailed BR01 27579 by 2.92 ± 5.41 pp, outside the two-point tolerance on the point estimate. The directional checks and pooled lower bounds in the design fail. No promotion. BR01 27579 was chosen as the next founder before these results. The observed half-point lead of the broad mean over this individual in 1,488 games is negligible.

**Film.** [Fixed-history readout](film_hold.json) reused only the original round-one trajectory, q32 with FORM_BODY off. At tick 2,220 the observed box was 6.676 units away. Across seven D0 pilots the highest probability of a full release was 5.96e−7. KC05 assigned 2.44e−8. That rescue is effectively absent even after combining teachers. [KB03](RESULTS.md) also shows why prescribing it everywhere would be a mistake. This readout did not train on the recording.

## Receipts · 2026-12-13 ET

KC05 ran 19:51:42–19:52:58. Invocation `c0f0ed53b5f545409eae255d984a99ce`, 693,519 student decisions in 18 rounds, one 512-wide actor. Final weight SHA-256 `50e2c58d31ed54f1cbb8bcab7e1b392748c80495ac8485b213371856b18334ba`. Both starting blends checked against independent CPU float64 arithmetic, plus batch counts, checkpoints and sidecars. Gradient steps were not replayed.

KC06 ran 19:53:19–19:59:33, invocation `9c89e44a09224ac69314c2aa813bdb54`. All 42 batches present. External receipt digest and independent score check below. Both checks use the same saved results, without rerunning the games. No live or human performance evidence.

From repository root with the local artifact venv, single CPU thread, CUDA hidden, TF32 off, no inherited BOPL settings, run

```sh
d=train/research/kit_cycle
train=6fb9addd2ce7e1db254c471d1cd54940882fc3912f95d9ede5e4bad81abb634d
closure=3462ae09c0d132bd8df39d18b2045a4d48545ec8d1de1ed795fd3d8fbc889853
panel=25d4f44db9d07420b9abd1fda055b027996c8b7b99497b48eff977f03ae2a7a6
receipt=8ccb1050796c667768e5b6090cb31792ba154f31f1bae22e1e39922b825a873a
python -B "$d/anchor.py" verify "$train" "$closure"
python -B "$d/cross.py" verify "$closure" "$panel" "$receipt"
python -B "$d/check_cross.py" "$receipt"
python -B "$d/film_hold.py" | diff -u "$d/film_hold.json" -
```
