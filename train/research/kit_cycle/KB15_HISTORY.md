# KB15 · Does the displayed jump history explain why Roll continues?

Use the [verified KB15 recordings](KB15_RESULTS.md) only. The jump groups differed in actual next Roll responses to removing the extra buttons by −15.92 ± 5.52 points. Their opening states may differ. Test whether varying the displayed jump within the **same** state and incoming memory changes this response. This exploratory analysis leaves all decisions and endpoints intact.

## Within each start

Include all 898 edited lanes of 2,976 paired starts. At the decision immediately after each eligible first request (31–59), use the base observation and incoming recurrent state. Keep aim, hold, Roll, earlier actions and all other inputs fixed. Cross the original companion ability bits versus neither with the following jump histories.

* Off at the request, run zero.
* On at the request, run one plus the immediately preceding jump streak, capped at 16. Reconstruct it from up to 15 earlier actions, including on originally off lanes.
* As a secondary check, on for the first time with the two visible earlier jump bits cleared and run one. Compare to on with the actual earlier history among starts with a preceding jump.

Each companion run is one when present and zero when absent. Compute the marginal probability of requesting Roll over the legal button distribution. Use changes in percentage points, oriented neither minus original companions. Focus on **the change with jump on minus the change with jump off**, paired within every start. Also report changes at the observed jump, both actual arms' probabilities and draws, the stripped arm probability minus the prediction from changing only the displayed companions, and counts of exact matches in inputs, logits and updated memory after this substitution. Count unequal masks separately. If a next decision lacks full button legality, stop and document before interpretation. No synthetic input reaches the simulator.

Report pooled, both rivals, each order, each initial jump group and whether the immediately preceding jump was down. Report map support and 1.96 paired standard errors via ratio residuals across all 124 maps as in [KB15 jump](KB15_JUMP.md). Include observed jump on minus off contrasts with paired residuals. Sparse widths are approximate. Changing a history input need not match acting differently. Even perfect agreement at this decision would establish neither a completed dash nor improved play.

## Checks

Use the [original CPU guard](KB15.md#release), sealed P, C and S, rerun the independent checker and verify assignments and hashes. Require both original prefixes through decision 60, all live original pilot samples (before stripping at the root), actual inputs including the three displayed actions and capped runs, identical incoming memory across arms on the next decision and exact observed logits and updated memory. Validate the original query cells against the sampled actor. Use fresh scratch, externally hash the replay manifest before scoring, require synthetic tests, an independent numerical reconstruction and a separate native replay spot check. KS09 remains sealed.
