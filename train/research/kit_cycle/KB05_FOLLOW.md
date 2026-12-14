# Does a simultaneous request affect what happens next?

Supplement to [KB05](KB05.md), written during collection and before opening results. Run after closure, native replay, separate reconstruction and review. Keep this analysis out of the primary decision.

The first legal choice can also change the inputs on the next decision. The native release rule in train/bopl_puffer.h disallows consecutive free Bow presses after the Bow bit was held. Count the legal availability of any Bow code and actual requests on the next decision, retaining ended games in a separate count. Track known-controller activations of both Bow and Drill within 12, 60 and 300 ticks starting at the edit. Require distinct activation windows for a sequence. Count ambiguous windows separately. The horizon always includes these 300 ticks when the game continues.

For the 2,976 starts, compare the original request against two ways of resolving it. Choose just the earlier of Bow and Drill in the assigned slot order, or just the later one. The choice is fixed by assignment. If no trigger is present retain the unmodified game for both. This checks whether retaining the earlier of the two ability buttons reproduces the subsequent combination. Mjolnir can also have been requested. Separately report the count of immediate activation patterns matching the original. Do not condition outcome differences on a post-action match.

Report paired effect on early contribution and completion of the two-ability sequence using all starts, keeping every map. Include results separately by rival. As in KB05, held bits, readiness, actual activations and early score are distinct. These contrasts do not identify the cause of any difference between trained policies.
