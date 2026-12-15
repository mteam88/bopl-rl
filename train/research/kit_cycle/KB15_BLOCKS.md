# KB15 · Where in the current observation does the matched difference appear?

The [matched queries](kb15_pairs.json) assigned +34.45 ± 10.68 points of a +38.32 ± 16.38 point gap to the observation outside the displayed action history. Use the same 154 pairs and same button inputs. Split **only** that term. No new gameplay, selection or change to decisions.

## Comparison

Use the exact [v4 input layout](../../../eval/layout.py) and replace six disjoint blocks, ordered here from bit 1 to bit 32. Ranges are zero-based and half-open.

| Bit | Block | Columns |
|---:|---|---|
| 1 | Global including clocks and counts | [0,66) |
| 2 | Self player and body | [66,110) |
| 4 | Primary opponent and relation | [110,166) |
| 8 | Terrain, rays and geometry extension | [192,492), [4812,4836) |
| 16 | Ability slot rows | [684,1116) |
| 32 | Remaining player, entity and slime rows | [492,684), [1116,4764) |

Hold the common displayed buttons fixed. Keep the critic block zero. At each of the four backgrounds (bit 1 displayed aim, bit 2 incoming memory), use all 64 combinations of blocks. Set bits mean data from the originally jump-on member. Evaluate only the next Roll marginal. Require exact equality with all eight [previous cells](KB15_PAIRS.md) at the endpoints. Check the actual actor configuration for whether it uses the geometry extension. Some fields repeat or reflect other inputs, including self information in the pooled rows. A block attribution does not measure the importance of all representations of one physical property.

Average each block's marginal changes over all 720 replacement orders within each background. Combine backgrounds with weights 1/3, 1/6, 1/6, 1/3, the frequencies before the observation replacement in the original six orders. The six terms must sum to the original observation term for every pair. Focus on the self block as a possible cue for whether Roll continues. As a check, report its change when it alone is replaced from the fully off endpoint, and when it is last to be replaced at the fully on endpoint. Give all terms, pair counts, map support and 1.96 standard errors clustered over all 124 maps for all pairs, same rival, each same rival separately, each order and the three [timing](KB15_TIMING.md) groups. Preserve repeated starts and equal pair weighting. Sparse subsets are descriptive. Hybrid comparisons cannot establish what would happen in a coherent game state.

## Checks

Use the KB15 CPU rules, sealed P, C, S and history H, and verified external pair manifest and report. Reproduce matched membership, recorded base prefixes, live pilot draws, original logits, memory, legal button masks and prior cell probabilities. No query enters a game. Write fresh scratch only and seal the completed queries externally before scoring. Require synthetic tests, independent numerical reconstruction and a separate replay spot check before interpretation. Leave KS09 sealed.
