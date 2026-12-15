# KB19 proposal · Does sampling aim for the new button code improve a Beam edit?

The [KB18 result](KB18_RESULTS.md) ruled out advancing an unconditional first-ready request with unchanged aim. The [world input analysis](KB18_WORLD_RESULTS.md) found no clear winner among geometry, entity and slime inputs. Stop subdividing that sample. Test the complete native action instead of fitting a cutoff to those 486 examples. This is a proposal for a simulator diagnostic. It releases no games or training.

## Feasibility before games

Use only the verified KB18 base tapes to check whether changing the button code would change sampled aim at the 382 original edits. Require full reproduction of the 486 eligible windows, 104 natural Beam requests and 2,976 assigned starts. Replay the base from reset, matching every live pilot packet, both legal masks, incoming memory and all prefix telemetry. Use original batch shape, positions and sampling stream. At each edit decision record the generator state immediately before aim sampling. Draw from the alternate distribution on a separate generator with that state. Require exact equality with a second full native call on a cloned generator where only the return value of the button draw is changed on eligible lanes. Never propagate these queries.

Measure the number of changed aim codes, transitions to and from neutral, and absolute circular bin distance on nonneutral pairs. Report the conditional distributions' total variation and frequency of changed draws over edits and over all assigned starts, pooled and by rival, seat and order. Use 1.96 paired standard errors over 124 maps including empty maps, with ratio residuals for differing counts. Keep outcomes blinded for this check. Zero support stops the proposal. For nonzero support report the maximum possible score gain from the observed fraction of changed packets. A large upper bound would still supply no evidence of a benefit.

## Prospective test

Freeze new disjoint seeds and a native schedule before any games. Retain the [KB18 assignment and eligibility](KB18.md#assignment-and-intervention) and compare three arms over 2,976 fresh starts each, including every unedited start.

1. Native play.
2. Add only Beam at the first qualifying window after Roll when no ability was sampled. Keep the original sampled aim.
3. Make the identical button edit, using the [same native actor](../../../eval/gpu_eval.py#L311-L333) to decode aim conditional on that edited button code. Preserve the jump bit, hold, recurrent transition and opponent draw. Reuse the aim random draw at the original batch position.

Require identical prefixes through the pre-step state, the same button and hold packets in both edits, legal aim, exact generator alignment and matching immediate opponent packets. If the two edits yield the same aim, require identical complete games between them. All unedited starts must reproduce native games exactly. Both policies react from the next decision, D0 repeat four, with one native actor per seat. No hidden-state substitution, trajectory selection, aiming heuristic or intervention after that decision.

Primary is terminal score of arm 3 minus arm 2. Also require arm 3 to beat arm 1 before advancing. Both contrasts must have positive lower bounds and positive mean on each rival. Use wins one and draws half with paired means and 1.96 standard errors across 124 map means over all assigned starts. Report arm 2 minus arm 1 regardless, all edit and aim counts, W/L/D, timeouts, both seats, six orders, rivals, early finishes through tick 600 and late finishes from 6,960 treated as draws for sensitivity. Never restrict the primary to changed aim or observed activation. A positive result would require fresh replication and separate transfer to a native actor.

Require an independent review of sampling and trigger logic, synthetic checks, excluded native fixture, full preflight, separate protocol and registered release before play. Preserve all prior seals and interruptions. No automatic follow-up.
