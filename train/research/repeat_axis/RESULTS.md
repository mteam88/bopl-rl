# RA01 result — 2026-12-12

**Inconclusive. No full panel or training recommendation.** Both policies cleared the *necessary opportunity* screen, not a test of benefit. The positive tag produced long button sequences, but most of those sequences started with neither an active form nor a new activation in a separate repeat probe. For another investigation I would distinguish slot input from observed use before spending on many more simulations of arbitrary nonempty buttons.

[Preregistration](RA01.md) · [Design](README.md) · [Frozen hashes](freeze.json) · [Receipt](support.json). Historical direct D0 policies only, 24,576,000 learner decisions each, no H01 or live data. Both use the mixed training-map and kit distribution. Timed 313.51 CPU s for RA01 on one nice-15 thread pinned to core 11; separate RA00 smoke 8.99 CPU s. Input hashes checked before, after and independently on readback. The receipt retains aggregate counts and an SHA-256 commitment to fixture records, not individual outcomes. Independent direct binomial sums reproduced each p and upper tail bound to within 1e−10. All 81 combinations of four ternary outcomes satisfied the cross-fit gain formula and support bound in an enumeration check.

| Unit: independent eligible opening root | 12401 | 12402 |
|---|---:|---:|
| Attempted fixtures | 1,310 | 1,265 |
| Rejected before tapes: terminal / no eligible input | 58 / 52 | 60 / 5 |
| Eligible, including target seat 1 | 1,200 (623) | 1,200 (610) |
| ± give different 64-decision payoffs on tape A | 64 | 68 |
| ± differ on **both** A and B | **9 (0.75%)** | **18 (1.50%)** |
| One-sided exact p at q=.01 | .2411 | .9634 |
| 97.5% one-sided upper q | 1.419% | 2.360% |
| Upper bound on absolute expected sign gain | 0.7095 pp | 1.1802 pp |

Under this exact proposal, tape-A ties make both cross-fit terms zero, so B was required only on the 64 and 68 discordant roots. Each policy has 1,200 observations, not 1,264 or 1,268 independent games. The rejection cutoff was ≤5 events; neither rejected. Upper bounds are simultaneous at least 95% over two policies under the fixture sampling model. **These are ceilings, not estimated improvements.** The experiment deliberately discarded signs and did not measure alignment, raw-policy strength, or the temporal control. Both disagreements can point in opposite directions. Unfinished, drawn and timed out windows all have neutral payoff. A decisive result on only one side of a comparison can count; this is not a winner-flip metric.

| Descriptive only; out of the same 1,200 roots unless stated | 12401 | 12402 |
|---|---:|---:|
| Previous slot present / strict cooldown-ready | 1,199 / 99 | 1,200 / 68 |
| Slot activated on preceding source decision | 163 | 169 |
| Already in the same visible active form at root | 185 | 203 |
| New slot activation on independent four-tick conditional repeat probe | 30 | 36 |
| Active **or** probe activation | 215 (17.92%) | 239 (19.92%) |
| Root button followed by 8 same-slot renewals on A (+ / −) | 22 / 0 | 57 / 0 |
| Active or probe-positive among those + sequences | 8 / 22 | 12 / 57 |

Slot use is not the training counter of button presses. It uses native per-slot activation deltas and active-form bit 8. Strict cooldown readiness (bit 4) alone misses context such as being in a form; see `native/src/rollout/mod.rs` ability entry and slime export. A probe miss does not prove unusability: the probe samples one jump and aim, some skills become usable later, and an existing form need not benefit from holding. A nine-decision span measures input, not a charge or successful skill. It may also start mid-streak.

**Next hypothesis, not authorized or run:** locate roots using prebranch actual activation or existing form, not probe outcomes from scored trajectories. Compare predictive value to equally expensive age- and activation-matched random control on fresh lanes, log the coverage of such roots in the original source stream, then translate conditional value back to unconditional impact. Without this denominator a sharper selector may just act vanishingly rarely. This screen says nothing definitive about learning with temporally correlated exploration, longer-horizon effects, mature policies or humans.
