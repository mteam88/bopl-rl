# E00: where does the cross-scored Q difference occur?

Run from the repo root **after E00 closes**. This reads and verifies the existing receipts, replay and labels via `fork_effect/report.check`; it does not generate new labels.

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export BOPL_RL_FORM_BODY=1 BOPL_QUIET_OVERFLOW=1
unset PYTHONOPTIMIZE PYTHONPATH BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE
nice -n15 taskset -c 11 native/artifacts/rl/venv/bin/python -B train/research/effect_mechanism/mechanism.py --pin 303e514eab18f866004ef17051f8a9dfff5e8ff784548b48cd9ad1baabcc84cb
```

Or reuse `receipt, _, series, _, labels = report.check(report.PIN)` and call `mechanism.analyze(series, labels)`. For synthetic tests only, replace the script and arguments with `-m unittest discover -s train/research/effect_mechanism -v`.

For each selector horizon (`h1`, `h3`, `h6`), choose the first maximum Q on one draw, then **both score and classify** the chosen and raw branches on the other draw through decision six. Average both directions. Terminal states carry forward. Comparisons are counts, not independent samples. Each contributes mass `1 / (2 × sampled roots in game × games)`; empty games retain their zero contribution. `net` is the weighted Q difference, not a conditional average. `positive + negative = reward + leaf = net` (negative is signed; leaf is the residual after accrued reward). Totals are checked against E00’s equal-game `vs_raw`.

* `activation`: raw retained; otherwise own cumulative slot counts first differ at decision 1 or later (3 or 6), match with some own activation, or neither branch has any own activations (`rival_only` or `neither`). Matched snapshots do not establish exact timing.
* `deaths`: raw retained; otherwise changes in both players’ death counts, a directional change for one, matching nonzero events, or no deaths by six.
* `joint` crosses the two partitions. Each full partition separately adds to the total; do not sum across partitions.
* `no_activation_packet` subdivides only `activation.neither` by requested jump and aim changes at the root, not executed movement. No new activations on either side does not exclude ongoing effects.

These are descriptive associations, not causes or estimates of game wins. The branches share the critic, simulator and opponent model.

## Closed E00 · 2026-12-12

[Original report](report.json) and [event partition](mechanism.json), pin above. Exact replays of 407,472 D0 decisions supplied 16,181 sampled menus (at most 64/game), 496 games including 74 empty, 124 maps. Equal-game cross-scored h6 Q vs raw, with paired map 95% intervals: selecting at h1 **+.000686 [−.006454, +.006106]**, h3 +.012238 [+.005733, +.018901], h6 +.032154 [+.022939, +.043110]. Selecting at h6 also beat timing-matched uniform by +.037207. This qualified **only** for [E01](../effect_fit/PLAN.md), not new games or deployment. Shortening to one step lost the evidence of an advantage.

The h6 gain splits into +.016847 accrued and +.015307 leaf. +.012890 net occurred when neither player had any new activation in either branch; separately +.013770 occurred when own deaths fell with rival deaths unchanged (241 of 32,362 directional comparisons). These overlap. An ability-choice-only explanation is too narrow, and the shared critic and rival model may still be wrong.
