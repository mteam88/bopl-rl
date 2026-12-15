# KB14 · Does the recent button combination change the next Roll request?

An exploratory query on the [closed trajectories](KB14_RESULTS.md). The original continuation counts and score loss are known. No new games, altered action streams, training, policy selection or change to any decision.

## Comparison

Use the same decision 31 populations as the [continuation analysis](KB14_FOLLOW.md). Reconstruct the natural 50 base Roll activations and the 2,875 added Roll activations. Both populations had all buttons legal at decision 32. Keep them separate. Use all six orders, both seats and both rivals, with no filters on subsequent action, persistence or score.

For each decision 32 query preserve the original incoming recurrent state and all other inputs including aim, jump, earlier actions, slot timers and body state. In the [most recent action](../../bopl_puffer.h#L939) set each of the two non-Roll ability bits to 0 or 1 along with its corresponding run length. There were no earlier ability presses through decision 30, so use zero or the observed one-decision Roll run for that lane. Require exact agreement with the recorded packet and observed runs first. Never change the Roll bit or run. Evaluate the four combinations in physical slot order, ignoring jump when identifying the two other slots. Include the observed combination and require its logits, memory and probabilities to match the unmodified query.

Focus on the paired change in marginal Roll request probability from both other bits absent to both present in the 2,875 edited openings. Give each single-bit change separately, labeled by ability, and the interaction. On natural starts report the same contrasts and the observed combination minus both absent. Report observed probabilities and actual draws on both populations and count how often either other timer was ready at 31. Give pooled and per-rival percentage points and ±1.96 map-clustered standard errors as in [KB13 history](KB13_HISTORY.md). Include the number of represented maps. For the 50 natural starts on 20 maps these widths are approximate.

The artificial combinations need not reproduce the state reached by actually pressing those buttons. This isolates sensitivity to a visible part of the history at one decision. It cannot establish that adding buttons, holding Roll longer or changing when it starts will help score.

## Checks

Keep the KB14 CPU environment and guard. Require verified P, C and primary report S from the closed results. Check input hashes, reconstructed assignments, exact prefix telemetry and original pilot samples through decision 32. In the edited arm first check the original draw against the base tape at 31, then apply only the recorded edit before continuing. Require unchanged sampled memory at 31, exact original policy logits and updated memory at 32 and every relevant legal mask. Save only to fresh scratch outside reservations. Require synthetic checks, a separate numerical reconstruction and an independent replay spot check before interpretation. KC15 stays independent.
