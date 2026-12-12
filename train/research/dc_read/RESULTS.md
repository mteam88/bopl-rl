# DC01 · Broad continuation won on mixed kits; concentration paid on its own four kits

**2026-12-12. Nominate both G endpoints together for replication screening, not promotion.** The [prespecified test](../proposals/D0_CONTROL.md) closed once at 15:46 ET. CPU `verify-panel` and an independent reconstruction from 30,752 raw results agree on all four decisions and every map delta. This measures fixed simulator actors, not a human opponent or the reliability of training.

B is the frozen 142B EMA (declared nine-tick training, zero delay here). G and R each restarted from B and trained for 245.76M learner decisions against frozen B per seed (12881, 13137). G replaced R's four ordered Close Brawl learner kits with broad triples in 256 rows, keeping the opposing columns fixed. R is historical. Both used the final raw weights. All evaluations: zero added delay both seats, repeat four, FP32, FORM_BODY on, 124 maps, seats reversed with kits following roles. Settings rest on pinned code and preflights, not direct hardware readback for every game.

## Results

Score is wins plus half draws divided by all games. The broad opponents are related to B (70B, S2); target opponents differ, so do not subtract panels to estimate a kit effect. Each entry pools both seeds when applicable. The same B games are counted once.

| Pilot | Mixed kits vs 70B/S2: W/L/D | Score | Four attack kits vs B: W/L/D | Score |
|---|---:|---:|---:|---:|
| B | 2356/1540/72 | 60.28% | 651/334/7 | 65.98% |
| G | 5029/2720/187 | 64.55% | 1460/511/13 | 73.92% |
| R | 4752/2977/207 | 61.18% | 1614/357/13 | 81.68% |

| Difference (pp) | Mixed kits | Four attack kits vs B |
|---|---:|---:|
| G−B | +4.27 [+2.29, +6.24] | +7.94 [+3.78, +12.10] |
| R−G | −3.36 [−4.99, −1.73] | +7.76 [+4.66, +10.86] |
| R−B (support only) | +0.90 | +15.70 |

Approximate simultaneous 95% intervals for the four planned comparisons: mean paired map difference ± 2.498 SD/√124. They reflect scenario variation, not training-seed uncertainty. Maps are a related fixed catalogue. See [full summary](summary.json) for map deltas, matchup counts, seeds, rivals, strata, seats and timing.

- **Replication:** mixed G−B cleared +2 pp and a positive lower bound. Both seeds (+4.15/+4.39), opponents (+3.78/+4.75), random/authored strata (+3.55/+4.98) and seats (+3.64/+4.89) were positive. Recoding games reaching tick 6,960 as draws leaves +3.52. Late rate fell 4.37 pp; timeout rate rose 0.14 pp. No point veto, including per stratum.
- **Concentration:** no broad nomination, and no equivalence within ±2 pp. The entire broad R−G interval is negative, but it crosses −2. Target stress passed: both seeds positive, +7.54 pp after late recoding. About half R's target gain is shared by G.
- **Re-attack (remaining 5,952 games):** B attacking G₁/G₂ went 592/390/10 and 589/398/5; R went 1511/459/14 and 1483/487/14. Switching the defender from B to G denied R 5.87 pp but also denied B 6.07 pp. Interaction −0.20 pp. R still gained +16.33/+15.47 pp over B attacking the same respective defenders. No evidence the specific weakness is fixed; no fresh attackers yet.

## What the comparison does and doesn't isolate

The [exploratory accounting](report.json) splits score minus ½ by finish time, **on the whole denominator**. Mixed G−B contributed +2.17 / +1.35 / +0.75 pp through tick 600 / ticks 601–6959 / later. R−B contributed +2.03 / −0.49 / −0.64. Early mixed gains were similar; G's advantage over R mostly came later, including before sudden death. Target R−G was +8.49 / −0.96 / +0.23. Time is itself an outcome, not a randomized intervention.

No exact training pair repeated in 992 broad worlds. G's ordered learner kits recurred in 10 worlds (50 unordered), R's in none; shared training defender kits recurred in 21 (89 unordered). G saw one of R's target kits in order and another as a permutation across its two tables. No target defender repeated a training multiset. Mixed G−B was +3.57/+4.77/+5.22 pp for 450/457/85 worlds sharing at most 0/1/2 abilities respectively with the closest target kit. The last subgroup reverses sign across strata. No causal or subgroup claim.

G−B bundles optimizer restart, extra D0 updates against B, finite kit exposure, delay acclimation and raw vs EMA. R−G also changes pairings and episode exposure: G finished 221,783/228,962 games vs R's 818,564/831,282. Length responds to learning. Only G reported entity overflow (9,399/4,797 rows in 1/2 flagged updates; last-forward telemetry, lower bounds). Neither contrast isolates D0 itself or justifies scaling.

## Closure

[Reproduction](../dc_run/README.md) · panel pin `4b14178b59b984a84c7e7dc200f06f3b1ef3261a70ed8357683a3ca3f75ce6a1`. Seven strict pilots then 124 × 248 scored games, no exclusions. Summary SHA-256 `749da4dd2a9b92711524d6c74c60bf6e6789d206a46030581c77b53bb280682f`, receipt `6480093e5deb2fcd92c76347d37b3ec87ea0f52720712fa62ca05df485e79d28`. Use [read.py](read.py) after verification to reproduce the exploratory report, SHA-256 `b35d5bcef899f003b8033fe8bd07974af79d3cb70cffeba788570877b3a365aa`.
