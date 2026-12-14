# KB08 secondary check · When do the openings diverge?

Freeze before inspecting outcomes. The [main analysis](KB08.md) counts contested first activations in each arm separately. To find out whether different abilities can activate under matching requests in the actual games, pair Dash first with Dash last, preserving Rock and Meteor's relative order. Use all 992 pairs for each pilot. Keep both rivals and seats.

Align the pilot buttons by assigned ability. Count first-decision Dash requests on each side and their paired difference. Find the earliest decision with any pilot activation in either arm, stopping at the shorter tape. Include this decision. Partition pairs by the first observed discrepancy through this prefix.

1. Missing or changed controller IDs, then differing aligned timer flags take precedence within a decision.
2. Compare both packets including angle, jump, ability buttons and hold. Record a pilot, rival or simultaneous change. For pilot changes distinguish a difference in requested abilities alone from all other changes. Count when identical physical button codes request different abilities.
3. With packets equal, compare opponent activation counts by slot, then pilot counts by ability. Separate a pilot difference with exactly one activation each and both activating their earliest ready pressed ability from other activation differences. For this first case require at least two jointly requested ready abilities including Dash.
4. Keep matching activations, unequal ends without an observed activation, and no activation separate.

For each partition report counts and contributions to the main early score and first Dash activation differences, with all pairs in the denominator and widths of 1.96 standard errors over paired maps. Verify the sums against both main contrasts. Prefixes match only on these recorded fields. Neither identical hidden states nor identical policy probabilities follow from shared draws or agreeing inputs. These descriptive strata depend on play. They can motivate a separate controlled intervention, never a change to the original analysis or an estimate of causal mediation.

After clean closure and both verifiers use the CPU environment from KB08 with kb08_prefix.py P C.
