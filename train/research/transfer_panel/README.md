# T01 · Does a simulator gain survive player kits and targeted opposition?

**Proposal, December 12, 2026.** Non-selecting development diagnostic alongside [H01](../horizon/PROTOCOL.md). No results, candidate weights or holdout opponents used to build it. Does not change H01 or authorize scoring. Reproduce the fixture only, from the repository root:

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
P=native/artifacts/rl/venv/bin/python D=train/research/transfer_panel
nice -n15 "$P" -B "$D/fixture.py" | diff -u "$D/frozen.json" -
nice -n15 "$P" -B "$D/test_fixture.py" -v
```

## Inputs

Four self-reported Steam loadouts, not inferred from Matthew's games. Links checked December 12; dates as displayed by Steam. These are plausible play styles, **not** evidence of strength, counterpick efficacy, prevalence, verified identities or current tournament rules. Use the first or explicitly preferred option in each linked post; the pairing is our intervention.

| Player and post | Kit (local IDs) |
|---|---|
| [nero.wilde.10, Jan 24 2026](https://steamcommunity.com/app/1686940/discussions/0/770811663800850406/#c691999379595325943) | Drill 26, Teleport 25, Gust 7 |
| [ultimate baldness, Jun 19 2024](https://steamcommunity.com/app/1686940/discussions/0/4346617656895082189/) | Rock 9, Grappling hook 27, Missile 10 |
| [Gecko479, May 3 2024](https://steamcommunity.com/app/1686940/discussions/0/6413764078188708628/#c4365753686151064269) | Black hole 18, Growth ray 8, Beam 28 |
| [SociopathJeff, Apr 30 2024](https://steamcommunity.com/app/1686940/discussions/0/6413764078188708628/#c4365753515840414380) | Engine 5, Dash 2, Grappling hook 27 |

None is an unordered match to the 21 authored training triples; **all are possible in random training**. The three stress opponents instead use their own historical ordered kits, including a repeated ability and overlaps with authored triples.

[frozen.json](frozen.json) pins the S2 generalist EMA and three W2 exploiter EMAs. Each exploiter's initialization hashes match S2 (weights **and** metadata); league target labels also name S2. This does not certify who they actually played. All four use the FP32 v4 format, 4,836 observations, writer 112, h512, AR aim, legacy flags 0. Learner delays were S2/rewind 9, drill/magnet 5 despite a shared observation ring of 9. Verify learner-first assignments against all 240 embedded rows per specialist (60 per kit), not filenames. These are one family of historical development models, not independent replicates or adaptive best responses.

## Future execution contract

* Freeze all eight H01 final EMA identities, validate H01 recipes and evaluator preflight, then reuse its Rust/FP32, 240 warmup, stocks 0, repeat 4, 10,800 cap, temperatures 1 and **both delay overrides 0**. No search, kit swaps inside pairs or checkpoint choice. Preserve A flags 0 or 5 and B flags 0 by seat. Recheck compiled binaries and target runtime wiring; the C task test alone cannot establish in-game parity.
* For each `name, opp, kw` from `fixture.blocks(fixture.roster())`, match A's training seed to the name prefix. Use the opponent path in the manifest and `**kw` with `gpu_eval.evaluate_matchup`. Require every returned row in `fixture.schedule(kw, flags)[0]` order with exact task fields, identities, D0 receipt and valid outcomes. Store rows and hashes by **arm and full block name**, not world seed. No partial-block analysis. 108 blocks × 248 legs = 26,784 per arm (107,136 total). Each seed deliberately reuses the same shuffled 124 maps, task seeds and policy sampler streams across interventions and arms. Every game has its own slot. These are paired draws, not independent observations.
* **Asymmetric:** all six unordered kit pairings, 20–22 maps each per seed. Six joint orders per map (each policy sees each permutation once, not 36 crossings). `xy` and `yx` exchange ordered kits separately from swapping seats. Each two-leg seat swap keeps the kit with its policy. **Same kit:** opponent order fixed per map; all six A orders give one aligned and five misaligned controls. **Stress:** each specialist and S2 face the identical six A orders with the identical fixed B order; each external × specialist kit cell has 7–8 maps per seed. Differences include all effects of fine-tuning, not just style.

## Rejection rule

Score A 1/½/0; timeout is a draw. Average seats and then orders within map. For every H01 contrast (same coefficients and orientation, no winner selection), report the asymmetry score averaged across roles, the misaligned same-kit score, and each of three specialist scores. Separately show aligned minus misaligned, and specialist minus S2 on **that same stress fixture** (more negative means more vulnerable). Show W/L/D, timeouts, ≥6,960-tick proxy, proxy-as-draw score, non-engagement fraction and engagement time among engagements by seed, track, kit and training-map membership. Never censor late rounds.

For the five scores × three contrasts, form **124 map deltas** each, averaging both training seeds equally within map. Report mean ± `NormalDist().inv_cdf(1−.05/(2×15)) × sd(deltas)/√124` and each seed's sign. These approximate simultaneous intervals describe map/scenario variation for fixed weights, not variability over training seeds, players or an unseen population of kits. Treat remaining breakdowns as descriptive.

A positive H01 effect reversing on any of these five scores with both seeds negative and simultaneous upper bound below zero rejects a portable ranking. A >3 pp loss, >5 pp rise in late games or negative proxy-as-draw delta on any track flags a replication blocker, **not** proof of reversal. Wide intervals are inconclusive. Require separate fresh-seed replication, paired target-build tests and consenting development players; a replicated human reversal overrides a simulator win. No simulator result establishes superhuman play. Preserve untouched expert players for confirmation.
