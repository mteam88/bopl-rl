# KB15 · Several parts of the scene matter for continuing Roll

The actor's own player and body fields contributed **+3.52 ± 1.74 points** to the [matched difference](KB15_PAIRS_RESULTS.md) in next Roll probability. The largest estimate came from the combined player, entity and slime rows at **+19.04 ± 7.46**. These rows include information about both players, their positions and other objects. They cannot identify a single trigger. Among the 45 pairs with the same rival, the estimate for these rows was smaller and included zero.

[Design and column boundaries](KB15_BLOCKS.md) · [All estimates and widths](kb15_blocks.json)

| Observation fields | All 154 pairs, 42 maps | Same rival, 45 pairs, 26 maps |
|---|---:|---:|
| Global clocks and counts | 0.00 ± 0.06 | +0.09 ± 0.11 |
| Self player and body | +3.52 ± 1.74 | +2.89 ± 2.12 |
| Opponent and relative position | +3.84 ± 2.48 | +6.53 ± 3.93 |
| Terrain, rays and geometry | +5.05 ± 4.28 | +3.98 ± 4.67 |
| Ability slots | +3.00 ± 2.88 | +4.35 ± 4.95 |
| Player, entity and slime rows | +19.04 ± 7.46 | +9.93 ± 11.87 |
| Total outside displayed actions | +34.45 ± 10.68 | +27.76 ± 16.20 |

All values are points with 1.96 paired standard errors over 124 map clusters. They concern just 227 of the 898 eligible starts. Each pair compares originally jump-on versus jump-off after showing identical recent buttons. The self block alone changed the off endpoint by −0.02 ± 0.42. Replacing it last on the on background gave +10.63 ± 9.64. Responses depend on the rest of the input. The global block contains explicit clock fields but timing can also change the rest of the scene. Only 11 pairs began Roll at the same decision. No hybrid was played.

**Decision.** Keep the actor unchanged. Stop subdividing these selected pairs for now. [KB16](KB16.md) tests the terminal value of the natural Roll request itself in new paired games. A continuation probability cannot answer that question.

## Reproduction

Design 5a2c4c14, implementation 2680ae7f. Three synthetic tests passed. Replay matched the 181,100 live pilot packets and all 1,232 earlier probability cells exactly. The geometry extension was enabled. The nested comparison covered 39,424 queries. A second implementation using factorial weights matched all 117 estimates and widths within 5.7 × 10⁻¹⁴ points. Separate native replay of both seats and rivals in order 4 matched 9,984 probabilities exactly.

Under KB15 CPU conditions use [kb15_blocks.py](kb15_blocks.py) with `replay H_DIR E_DIR /tmp/FRESH/blocks` using the verified history and matched query directories. After successful exit externally hash complete.json as B and run with `score H_DIR E_DIR /tmp/FRESH/blocks B`.

- B `678100b0f92adc114e0cfe4bb8b299d8b3cdf0206347f2c6ea186c17f8d03833`
- Report `2eeb9ae114e3a9669bee1a7ef62d1dd557176c2a74f22f1f6fc146c77cfd14cb`
