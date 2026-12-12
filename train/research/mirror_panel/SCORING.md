# Mx01 · paired simulator screen

**Question:** Does training with ordered mirrors help beyond both ordinary continuation and the unchanged 142B actor? Separately, does ordinary continuation help over that actor? A pass nominates a *recipe for fresh replication*. No seed or checkpoint selection, claim of superhuman strength, or deployment follows from this score.

## Population and estimand

All three arms (`ordinary`, `mirror`, `base`) play identical scenarios within each block. Both players use zero artificial observation delay. Keep the ordered kits with the policies across seats. No late game, draw, timeout or losing map is dropped. Two seed blocks (14017 and 14273), four cells, four blocks per cell, all 124 maps, two seats: 7,936 legs per arm, **23,808 games**, 3,968 paired scenarios. Base is the same unmodified actor on both seed schedules, not two independent training runs.

* `iid`: independent concrete draws vs 142B. `same`: same authored triple in different orders vs 142B. `external`: player-sourced kit matchups with reciprocal roles vs S2. `stress`: W4 on its own kits, Close Brawl on blocks 0/2 and Magnet Pull on 1/3.
* Score A as win 1, draw ½, loss 0. Compute treatment minus control **within map**, equally weighting both seats, all blocks, cells and seeds. The complete grid has 64 legs per map per arm. Average the 124 map differences. `nonmirror_delta` is the equal average over `iid`, `external`, `stress`, not a filter on whether the random draw happened to match. `transfer_delta` averages `external` and `stress` equally, excluding both cells against the training bank. It tests a change of opponent and kits together, not an isolated effect of either. The four cells are deliberate stress tests; they do not estimate frequencies of human kit selection.
* Three fixed comparisons: mirror−ordinary, mirror−base, ordinary−base. Approximate simultaneous 95% intervals for the three pooled scores only: mean ± Φ⁻¹(1−.05/6) × sample SD of paired map differences / √124. Bonferroni does not require independent contrasts. Treating maps as exchangeable clusters is an approximation; these are all catalog maps, possibly related, with fixed policies and balanced schedules. These intervals describe scenario variation, **not** seed-to-seed uncertainty. Two seeds do not establish training reliability. Map means, not individual legs or 248 map×seed observations, determine the uncertainty.

## Gates and reporting

For each comparison require **all** of the following:

1. Pooled gain ≥2 percentage points (pp) and simultaneous lower endpoint strictly above zero.
2. Strictly positive gain separately in each seed block, in `same` pooled over seeds, across the other three cells pooled, **and** across `external` and `stress` pooled. This last veto prevents credit solely for beating the bank. No one cell may lose more than 3 pp.
3. Replacing **each arm's own** games at ≥6,960 ticks with draws still gives strictly positive pooled gain. No cell may increase the late rate by more than 5 pp or the timeout rate by more than 1 pp. This [clock proxy](../transfer_check/README.md) is not the engine flag or proof of stalling. These and the cell/seed guards are point checks, not noninferiority tests.

`eligible.mirror` requires both mirror comparisons; `eligible.ordinary` requires ordinary−base alone. Neither implies the other. A valid failure can be inconclusive. Report all comparisons regardless of sign. `arms` gives W/L/D, late, timeout and mean ticks overall, by cell, seed, seed×cell, seat and stress opponent. `contrasts.*.by_cell` and `by_seed` are differences. `map_deltas` uses ascending map ID; `bottom_delta` averages the lowest 13 paired map differences (ceil of 10%, ties by ID). Those noisy tails are descriptive only, not estimates on independently selected weak maps. All score and rate fields use 0–1 units, not pp.

**Power sensitivity, not data:** Let SE = assumed paired map SD / √124. For one contrast with true lift δ, ignoring guards and SD estimation, the normal approximation to passing the first gate is Φ((δ−max(.02,2.394×SE))/SE). At an assumed 10 pp SD this gives ~43% at +2 pp, ~83% at +3 pp; at 15 pp SD, ~18% and ~43%. The two required mirror contrasts share policies and games: don't multiply their powers. Joint success is no more likely than either marginal success, and vetoes reduce it further. Use measured dispersion to size an independent follow-up, not to relax the gates.

## Interface and checks

`score.score(rows)` consumes compact dictionaries with exactly `arm,seed,cell,block,map,seat,fixture,score,ticks,timeout`. Block, map and seat are zero-based integers; `fixture` is a unique lowercase SHA-256 hex ID per `(seed,cell,block,map)` shared by all arms and both seats. `timeout` must be boolean, true exactly at 10,800 ticks and then only for a draw. Missing legs, duplicates, unpaired fixtures and malformed records raise `ValueError`. The runner separately authenticates the scenario, identities, D0 settings and raw outcomes; an opaque digest is not proof of those inputs. Run the synthetic tests from the repo root with `CUDA_VISIBLE_DEVICES='' nice -n15 python3 -B train/research/mirror_panel/test_score.py -v`. No model files or game results are used.
