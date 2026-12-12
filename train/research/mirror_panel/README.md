# Mx01 · Can the mature policy improve at zero delay?

Prospective local development screen. Test **two controls**: is a continuation any better than doing nothing? Does changing the distribution of kits help beyond just continuing? A win against the frozen bank alone is insufficient. Use [the fixed gates](SCORING.md) for replication only. No replacement of the current player, checkpoint picking or inference about human strength.

## Motivation and design

The [archive audit](../transfer_check/README.md) found 274/337 older stocks-0 rounds shared an authored multiset but none shared its slot order. In the more recent 14 rounds, neither seat even used an authored triple. Neither session estimates the competitive distribution. The [H01 sampler audit](../kit_audit/README.md) also found that H01 scores ordered mirrors far more often than it trains on them. Matching both kits might improve the learning signal by reducing kit advantage, or merely teach a narrow policy that exploits slot order. We test the **existing** ordered-copy recipe against asymmetric and order-shifted games. It is not an attempt to mimic the archive frequencies.

* `base`: unchanged 142B EMA. Its sidecar declares delay 9; it is not a reliable full training history. Use the exact same weights as initialization and the fixed D0 bank. The control is also evaluated D0, not at its historical default.
* `ordinary`: both seats draw three times independently with replacement from 35 concrete abilities (IDs 2–38 excluding 12, 15). `mirror`: same pool, but a 0.5 reset branch copies seat 0's three slots in order to seat 1. This fraction is **not** a learner-row target. Report completed forced versus accidental matches and decision bounds from [trainer receipts](../mirror_train/trial.py). Forcing copies changes RNG consumption. The [native sampler check](../mirror_draw/README.md) rules out interpreting these as identical training worlds or fully independent seat streams.
* Seeds 14017 and 14273, reversed job order in seed two. Same parent, new optimizer per job, no EMA, final raw only, v4 h512 with legacy actions, repeat four, zero artificial delay both seats. Same [optimizer, style, horizon and rewards](../response/run.py) in both arms. 111 training maps, 128 workers, four buffers, 64 current self-play games and 64 against the four copies of step zero; 2/3 and 1/3 of learner rows respectively. No scripted opponents, pinned kits, W4 or S2 in these continuations. A legacy native default of 9 is not an effective delay: check the actual learner and each bank via live readbacks.
* Each job: 16,000 updates × 24,576 learner decisions = **393,216,000** (524,288,000 physical, 917,504,000 padded). Four jobs total **1,572,864,000 learner decisions**, plus two discarded 100-update plumbing tests on separate seed 14529. Not a training-from-scratch comparison. Don't compare a raw continuation's apparent gain with H01 EMA numbers on a different panel.

## Paired games

[Fixture](fixture.py): each training seed × cell × block gets a fresh task-seed range `184000000 + 1000 × (16 × seed_index + 4 × cell_index + block) + [0,123]`. The C driver seeds the environment RNG with the task seed; the world seed is its first xorshift. Each range has all 124 maps × both seats. Both seats keep the same **role's** ordered kit across the swap. All three arms use the same tasks, adversary and per-role sampling seeds in 248 fixed slots, including inactive slots in the forward pass. This pairs evaluation scenarios, not realized trajectories. Four blocks per cell, 32 distinct blocks × three arms = 96 batches, **23,808 games**.

| Cell | Foe and loadouts |
| --- | --- |
| `iid` | 142B; independent concrete triples with replacement. |
| `same` | 142B; each of 21 authored multisets occurs 5–6 times per block. Sample two **distinct** orders, even for repeated IDs. |
| `external` | S2; [four Steam examples](../transfer_panel/README.md), distinct rivals. Each map sees all four kits in each role and reciprocal ordered matchups within each seed on separate tasks. Each directed matchup occurs 82–83 times overall before seat swaps; each of its 36 slot-order pairs occurs 2–3 times. |
| `stress` | W4 close-brawl on blocks 0/2, magnet-pull on 1/3. Each foe gets each of its four fixed ordered kits 31 times per block and all four on each map across both seeds. Candidate gets independent concrete draws. |

Half the screen faces the actual training bank. S2 and W4 are different historical actors, **not** independent lineages or untouched holdouts. Report each cell even if pooled gains pass. All actors use FP32, no TF32, unit temperatures, D0, stocks 0, training Rust backend with form bodies on and ability spawns off. Not q32, visibility-filtered, or Unity. Keep full games, score draws ½, cap at 10,800 ticks. The 6,960 late proxy is not the engine bit. First sampled distance <12 units with both players active and role-indexed death counters are descriptive only. Neither proves aggression or stalling.

## Operation

Freeze the two digests in [STATUS](../../../STATUS.md) **before training**. From the repo root, use the RL venv, assertions enabled, no inherited BOPL overrides:

```sh
P=native/artifacts/rl/venv/bin/python
T=train/research/mirror_train/trial.py
E=train/research/mirror_panel/run.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES='' NVIDIA_TF32_OVERRIDE=0
"$P" -B -m unittest discover -s train/research/mirror_train -v
"$P" -B -m unittest discover -s train/research/mirror_panel -v
"$P" -B "$T" check
"$P" -B "$E" check
```

Only use the **recorded** `TRAIN_PIN` and `PANEL_PIN`, never capture fresh digests to bypass drift. Separate decisions, not an unattended script:

1. After H01, Tch01 and D01 gate close, audit the upstream receipts/logs, disk, GPU, PAUSE and conflicting units. Only then run `CUDA_VISIBLE_DEVICES=0 "$P" -B "$T" canary --pin "$TRAIN_PIN"` (includes the [packed routing test](../bank_route/README.md)). Recheck with `"$P" -B "$T" verify-canary --pin "$TRAIN_PIN"`. Review logs, device and delay proofs, deal exposure, optimizer motion, speed and resource feasibility independently before committing the full budget. No canary games scored.
2. If clean, `CUDA_VISIBLE_DEVICES=0 "$P" -B "$T" run --pin "$TRAIN_PIN"` then CPU `"$P" -B "$T" verify --pin "$TRAIN_PIN"`. Reconcile all four endpoints. Reject partials; no resumes, reusing a failed folder, dropping a seed or replacing an endpoint.
3. `CUDA_VISIBLE_DEVICES=0 "$P" -B "$E" run --pin "$PANEL_PIN"` requires those receipts, exclusive research GPU lock, free memory, no other compute process and no pause. Off-schedule batches at 185000000 + 1000 × index compare every actor's masked sampler inputs and recurrent update against the reference on CUDA before the panel. One-hour panel budget, ten-minute block alarms. No intermediate score reads. Verify on CPU with `"$P" -B "$E" verify --pin "$PANEL_PIN"` only after `native/artifacts/rl/mirror01/panel/summary.json`. Require reconstructed plan, 96 raw hashes and scores, then independent reanalysis before any replication decision. Preserve failures and raw records locally, not in git.
