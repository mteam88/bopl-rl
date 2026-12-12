# H01 · Neither factor advances

December 12, 2026. **Retain the legacy interface and γ=.995 as controls.** At standard discount the direct interface is nearly tied and its sign changes between training blocks. The apparent benefit of long discount on legacy disappears when late finishes count as draws. Combining both changes performs poorly. Don't select the highest cell, and don't spend another 12 learner-hours on a scratch ablation until we measure the gap to the mature policy. Only `outcome` remains eligible for [J01](../deshape/PROTOCOL.md); it is optional.

## Locked analysis

[Protocol](../horizon/PROTOCOL.md) · [reconstructed estimates](panel.json) · [training](training.json) · [generation check](reconcile.txt) · [behavior and hashes](behavior.json). All 48 blocks × 496 scenarios × two seats, D0, repeat 4, 47,616 simulator games. Final EMA only. Score = win + ½ draw. K2, R2, P1 with independent random triples and ordered mirrors, equal six cells. Cutoff = ≥6,960 ticks, not a state bit. All effects in percentage points.

| Effect | Δ [simultaneous 95%] | 12631 / 12632 | Random / mirror | K2 / R2 / P1 | Δ late rate | Δ late as draw |
|---|---:|---:|---:|---:|---:|---:|
| Direct | −3.45 [−4.38, −2.53] | −3.72 / −3.18 | −2.54 / −4.36 | −2.25 / −3.50 / −4.60 | +2.19 | −2.54 |
| Long | −0.30 [−1.21, +0.60] | −2.33 / +1.72 | 0 / −0.61 | −0.50 / −0.45 / +0.04 | +0.38 | −1.99 |
| Interaction | −6.30 [−8.11, −4.50] | −10.93 / −1.68 | −5.78 / −6.83 | −3.39 / −5.67 / −9.85 | −3.24 | −3.78 |

The intervals are simultaneous over these three **scenario** contrasts conditional on eight trained actors. Two blocks with overlapping worker RNG streams can't establish training reliability. Each block has different evaluation draws. In particular, the interaction varies sharply between blocks. A negative main effect does not say all single-slot designs are bad.

| Recipe | W / L / D | Score | Block scores 12631 / 12632 | Late | Timeout | Late as draw | Net W−L before / after cutoff |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy | 4888 / 6570 / 446 | 42.94% | 43.40 / 42.47 | 35.79% | 30 | 46.56% | −818 / −864 |
| Direct | 4880 / 6633 / 391 | 42.64% | 45.14 / 40.13 | 39.61% | 16 | 45.91% | −973 / −780 |
| Long | 5225 / 6229 / 450 | 45.78% | 46.53 / 45.04 | 37.79% | 38 | 46.46% | −842 / −162 |
| Both | 4419 / 6995 / 490 | 39.18% | 37.35 / 41.01 | 38.37% | 29 | 42.03% | −1898 / −678 |

* Direct minus legacy at .995: −0.30 (+1.75 / −2.34); at .9995: −6.60 (−9.18 / −4.02). Long minus short on legacy: +2.85 (+3.13 / +2.56); on direct: −3.46 (−7.80 / +0.88). The uninterrupted block alone supports neither pooled intervention. Keep the resumed block too.
* The entire +678 net wins for long on legacy decomposes into **−24 before, +702 after** cutoff. This is a decomposition, not a causal estimate among survivors. In contrast, combining both changes costs 1,056 early net wins vs long alone. The direct-only design changed three things together: available buttons, persistence and effective optimization/entropy scaling. It is not an isolated test of charging or ability selection.
* Secondary map sensitivity: on 13 training-excluded maps direct / long / interaction = −4.97 / +0.32 / −5.13. Means of the worst 13 observed maps per contrast = −10.30 / −7.85 / −19.55 (noisy post-selection). Negative on 94 / 62 / 101 of 124 maps, respectively. Unadjusted map-cluster 95% intervals [−4.25,−2.65], [−1.08,+0.47], [−7.66,−4.94]. Not a new gate.

## What changed from the short pilot?

Legacy latched only **38,567 / 11,147,560** decisions (0.35%), compared with 89.8% in the [early pilot](../../../docs/RENEWABLE_HOLDS.md). Different cohorts and opponents, not a longitudinal estimate. Legacy still pressed multiple abilities on 10.98% of decisions. Direct eliminated chords and latching, but it had 5.64 individual ability starts per 100 decisions vs 13.29 (a chord can count multiple starts), and 5.27% vs 13.93% of starts lasted ≥4 decisions. Neither is a cast count. At least one ≥30 s ability-button gap occurred in 4,644 vs 4,102 games of 11,904. Fixing the symptoms in isolation is not enough.

The eight runs committed 7,864,320,000 learner decisions in 8.046 retained trainer-hours (~252–278k/s by arm), excluding startup, evaluation and discarded work. Matched initial hashes within blocks; full schedules and retained clocks checked. The [abort](../tesla_abort/README.md) forced legacy 12632 back to 491,520,000 decisions, discarding at least 9,913 rollout updates' worth. Optimizer and EMA recovered; episodes, recurrence, native randomness and free-row head scaling restarted. Across retained processes, 11,011,765 dropped entity rows in 2,720 / 320,000 logged final-minibatch forwards; **not** a census or writer-overflow count. Counts summed across the reset. No other training alert. No evidence about live-human strength.
