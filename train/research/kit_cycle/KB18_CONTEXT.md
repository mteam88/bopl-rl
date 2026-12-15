# KB18 · What else changes when Beam becomes ready?

Freeze after the [readiness result](KB18_READINESS_RESULTS.md). On 486 eligible openings the adjacent-frame increase in Beam probability included +13.49 points from the timer and +7.03 from everything else. Split that second term while preserving the original arithmetic. Use only the closed base tapes and the same 486 decisions. No selection on draws, scores or future actions. No new games, training label or change to any decision.

## Queries

Use the [same masks, frame capture, timer fields and replay checks](KB18_READINESS.md). For each timer setting separately (earlier or later) cross three blocks, each from t−1 or t.

1. The 26 displayed previous-action fields beginning at V4_PREVIOUS_OFFSET, including aim, buttons and run lengths.
2. Incoming recurrent memory.
3. The rest of the observable input, including the current player and world rows. Keep its legal mask and its own Beam row location. Both frames have all buttons legal. Apply the selected four Beam timer fields at this location. Keep privileged inputs zero.

Query all 16 combinations in original batch positions. Use the actor's full legal button probabilities for Beam and for any ability. Require exact recovery of A, B, C and D from the earlier sealed replay for every analyzed lane. Also check natural inputs, packets, logits, memory and masks before any interpretation. Never feed a changed input, action or memory into the next step.

For each timer setting average the marginal effect of changing each block from earlier to later over all six paths from all-earlier to all-later blocks. Give equal weight to the two timer settings. Report the three signed contributions and their mean absolute magnitudes over openings. Require the signed contributions to sum to the registered remaining term on each opening. For each block also report its effect with the later timer minus its effect with the earlier timer, paired within openings. The three interactions must sum to (D−C)−(B−A). Main question is how much the current observable state outside previous actions contributes to the +7.03. Report pooled and by rival with all denominators, using the same 124-map residuals and 1.96 standard errors. Synthetic combinations can be inconsistent. These are effects on a fixed computation and cannot identify profitable actions.

## Verification

Use the original guarded CPU 5 environment only when free. Check the KB18 plan, closure and report, readiness source and report and all replay hashes. If temporary storage is lost, reconstruct only the verified closed base queries in fresh scratch and require the original sealed hashes. Do not resume interruptions. Require synthetic tests for placement, sign, interactions and reductions, a new externally sealed manifest, separate numerical recount and an independent native spot check.
