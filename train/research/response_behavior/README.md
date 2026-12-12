# Where the four-kit score gain appears

Post hoc accounting of [D01](../defense_audit/RESULTS.md) and [TX01](../transfer_audit/RESULTS.md), **not a new test**. Each entry below is a difference in points: average the two trained responses and subtract the unchanged 142B on the same kit and opponents, within each of 124 maps. ± is 1.96 sample standard errors across maps; no adjustment for exploring cut points or inference over new training seeds.

| Test | Games per actor | Total gain | Ended by 600 ticks | Ended later |
|---|---:|---:|---:|---:|
| vs 142B, original slots | 3,968 | +15.34 ± 1.64 | +14.31 ± 1.30 | +1.03 ± 1.48 |
| vs S2/K2, original slots | 1,984 | +13.94 ± 2.36 | +14.94 ± 1.86 | −1.01 ± 1.64 |
| vs S2/K2, rotated slots | 3,968 | +10.00 ± 1.67 | +10.02 ± 1.26 | −0.03 ± 1.21 |

Score minus ½ = (wins − losses) / (2 × **all games**). Partition its numerator at 600 episode ticks (nominal 10 s), retaining the full denominator. Across all 29,760 games the extra points show up almost entirely in early endings. On rotated slots, wins by tick 600 rose 20.21 ± 1.76 points, losses by that tick changed +0.16 ± 1.44. This is **not** a comparison of late-game skill: early wins remove opportunities for any later outcome. Switching which actor controls the opening with both memories warm would test whether the opening policy suffices. It still wouldn't establish why.

The rotated gain splits into +7.65 points on opponent-tagged deaths, +2.60 on environment-tagged deaths and a small offset elsewhere. These tags describe final attribution, not unforced mistakes. Both wins and losses with environment tags fell. Chord frequency averaged per game declined just 0.88 points on rotated slots; ability-bit run starts rose 1.09 per 100 decisions. Nonzero hold choices across all three strata totaled 2 for base, 0 for 12881 and 14 for 13137. Contiguous bits aren't the same as a multi-decision latch. These kits do not include Bow. No reason to optimize button rates or treat this as a Bow intervention.

From repository root with CUDA hidden, single-threaded RL venv Python: `python -B train/research/response_behavior/test_analyze.py` then `python -B train/research/response_behavior/analyze.py`. The latter rechecks both closed study audits and raw hashes, reconstructs map contrasts and validates the additive identities. JSON stdout SHA-256 `83aa71146ab851847a08271628ceee997221e1d38a0cff6503965428b8498c53`.
