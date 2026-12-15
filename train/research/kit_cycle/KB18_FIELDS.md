# KB18 · Which current inputs change the Beam decision?

Freeze after [context attribution](KB18_CONTEXT_RESULTS.md). Separate the +4.64 point observation contribution on the same 486 openings into four disjoint input blocks. Primary question is how much comes from the pilot's own ability state outside the Beam timer. No new starts, outcome selection, training, qualification or change to play.

## Blocks

Use [native rows](../../bopl_rows_v4.h#L476) with zero-based offsets. Require the same three unambiguous owned rows by physical slot and ability ID in both frames, stable row locations, all buttons legal, and zero privileged inputs. Stop on a mismatch. Keep the four Beam timer fields, 26 previous-action fields and incoming memory as in the [context study](KB18_CONTEXT.md).

1. Own ability state. In the three owned slot rows use columns 4 through 10 inclusive and 13, except the four assigned Beam timer fields. This includes other timers, active and charge fields. Positions stay with the world.
2. Players. Self and opponent inputs [66,166) plus player rows [492,684).
3. Clock. Simulation time, time scale, episode clock and sudden death fields at 0, 1, 2, 10, 11, 12 and 13.
4. World. All remaining observable inputs including terrain, rays, non-owned slots, entities, slimes and derived geometry. These can encode player information, history and time. This split concerns the writer's fields and cannot isolate physical causes.

## Attribution

Use all 128 earlier/later combinations of seven blocks at the original batch positions, with no feedback. Require exact recovery of all 16 context cells per opening for both Beam and any ability. For each of the eight settings of timer, actions and memory, split the change from all earlier to all later observation blocks by averaging marginal effects over all 24 paths. Average the two timers equally. Within each timer average over actions and memory with weights 1/3 for both earlier, 1/6 each for one later, and 1/3 for both later. These are the frequencies of the blocks preceding observation in the original six paths. Require the four contributions to sum to the prior observation term for each opening, separately at both timers and after averaging.

Report signed contributions, mean absolute contributions after within-opening averaging, and contributions with later timer minus earlier timer. Include the number of openings where each block changed. Report pooled and by rival for each request using 1.96 paired standard errors over the same 124 maps including empty maps, with the original assignment, eligible and map denominators. Hybrid observations can be inconsistent. No claims about the benefit of a request.

Require fresh guarded CPU 5 scratch, all KB18 and context seals, replay checks and prior report reconstruction, synthetic placement and path tests, independent numerical recount and independent native spot check. Follow the [context verification rules](KB18_CONTEXT.md#verification). If temporary files are lost, use only fresh verified reconstructions with matching hashes.
