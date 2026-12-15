# KB15 · Which inputs distinguish two starts with the same displayed buttons?

The [post hoc check](KB15_HISTORY_RESULTS.md) found a 63.23 ± 9.49 point difference in next Roll probability between two groups even after showing the same button pattern. The groups had different maps and orders. Freeze a narrower comparison before building hybrid inputs.

## Matching

Use the same 898 eligible KB15 base lanes. Pair every originally jump-on lane with every originally jump-off lane on the same map and physical slot order. Classify jump at the original Roll request. Enumerating membership alone gives 154 pairs using 227 distinct starts in 79 map and order cells across 42 maps. Weight pairs equally. Include the subset with the same rival, 45 pairs on 26 maps, separately and split it by rival. These pairs share the world and differ in seat. Other pairs can differ in seed, rival and seat. Report counts by order, seat agreement, root time agreement, unique starts and maps. No filter on later requests or outcomes. Do not generalize to the unmatched starts.

## Comparison

At the first decision after the eligible Roll request in each base recording, keep the [common button history](kb15_context.py) in all cells. The last two earlier actions have no buttons. The latest has jump and Roll alone, both runs one, hold left zero. Compare the next Roll probability with three inputs independently taken from the originally on or off member.

1. The three displayed aim triples including neutral flags.
2. The remaining actor-visible observation, including time, movement and opponent information.
3. Incoming recurrent memory.

Use all eight cells. Require both diagonal endpoint probabilities to reproduce history query column 5. Check equal fully legal button masks. Keep the recipient's other inputs fixed for each replacement. Orient changes from off to on. The focus is the contribution of memory to the matched gap, averaging its marginal changes over all six replacement orders as in [KB13](KB13_HISTORY.md). Show the corresponding aim and remaining observation contributions, require the three to sum to the gap, and report the memory change on each of the two diagonal observation backgrounds. Include all pair counts, probabilities and 1.96 paired standard errors of ratio residuals over all 124 maps. These are exploratory estimates with sparse support. Hybrid inputs may be inconsistent. No inference about the effect of actually pressing jump, strengths or human play.

Use only the original approved simulator and closed KB15 CPU conditions. Require the original P, C and S, the independently checked history report and external query manifest H. Validate archived hashes, assignments, all live base pilot draws, recorded prefixes, action history, updated memory and logits. Write only fresh scratch, hash the completed query set independently before scoring and require synthetic checks, an independent reconstruction and a separate numerical replay check. No hybrid inputs enter a game. No change to any study decision or active job.
