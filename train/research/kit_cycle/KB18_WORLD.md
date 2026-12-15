# KB18 · Where does the world input contribution come from?

Freeze after the [fields result](KB18_FIELDS_RESULTS.md). On the same 486 first-ready decisions, ask whether terrain, rays and derived geometry explain the largest share of the world contribution to Beam request probability. This is feature attribution on closed simulator tapes. It cannot select an action for deployment. Keep all game decisions and actor weights unchanged.

## Partition

Use only coordinates assigned to world by the [fields partition](kb18_fields.py). Require 4,439 such coordinates per eligible row. Split them at the verified native offsets, counting from zero.

1. Geometry, 324 values. Terrain and rays [192,492) plus the derived extension [4812,4836).
2. Entities, 2,304 values [1116,3420).
3. Slimes, 1,344 values [3420,4764).
4. Remaining global and slot fields, 467 values. Include the non-clock globals and the slot inputs left after removing own state and Beam timer fields.

Use the actual recorded fields, including any history or player information represented at multiple locations. Never recalculate one block from another during substitution. Check disjoint coverage, all earlier and later endpoints and stability of slot locations. No privileged inputs.

## Calculation and checks

Use the [fields protocol](KB18_FIELDS.md) for eligibility, CPU guard, replay and uncertainty. Require all prior seals, reports and exact recovery of every one of the 128 earlier field combinations for Beam and any ability on each analyzed opening. Query all 1,024 combinations in original batch positions without feedback. For each of 64 combinations of the six other blocks, average marginal effects over all 24 orders of these four world groups. For averaging over own state, players and clock use subset weights of 1/4 each for none and all, 1/12 each for every single and pair. For actions and memory use 1/3 each for neither and both, 1/6 each for a single block. Weight the two timers equally. Check that effects sum to the original world difference at every fixed setting of the other six blocks and to the previous world attribution at each timer and overall.

Report signed and mean absolute effects, counts changed, and geometry minus each other block with paired widths, pooled and by rival for both request types. Show assignment, eligibility and map counts. Take absolute values only after averaging per opening. Report all contrasts regardless of sign. Treat a largest point estimate as descriptive. Do not infer that any cue is necessary, sufficient or beneficial. End this decomposition here and use the findings to design an independently testable tactical hypothesis.

Require synthetic path, partition and reduction checks, independent numerical recount and a separate native spot check. Guarded CPU 5 only when free and enough stable time remains for replay, checks and saving. Use fresh scratch and externally seal before scoring. Preserve all interrupted reservations. No new play, training, automatic chain or change to the KB18 decision.
