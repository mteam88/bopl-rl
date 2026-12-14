# Why Bow appeared first more often

On the [closed KB04 tapes](KB04_RESULTS.md), **67 of the student's 116 extra Bow openings came while Drill's timer was still below or at its threshold** at the start of the decision. The count with both buttons pressed in that window rose from 508 to 568. Counting only the first activation makes the student's behavior look more different from its teacher than counting the buttons it requested.

[Reconstruction](kb04_readiness.py) · [Full counts and readiness times](kb04_readiness.json)

## First activation through tick 300

Each actor played 2,976 openings on the same worlds. These rows partition single-slot Bow and Drill first activations, in the order shown within each ability. The change is student minus joint in percentage points of all starts, with 1.96 paired standard errors over 124 maps. The remaining 102 Mjolnir openings for each of those actors and 720 student vs 721 joint starts without a cast stay in the denominator.

| Activation and pre-step conditions | Ordinary | Joint | Student | Change |
|---|---:|---:|---:|---:|
| Bow, Drill timer low | 510 | 548 | 615 | +2.25 ± 1.35 |
| Bow, Drill ready but omitted | 160 | 110 | 118 | +0.27 ± 0.75 |
| Bow, both requested and ready, Bow earlier | 432 | 542 | 583 | +1.38 ± 1.23 |
| Drill, Bow ready but omitted | 206 | 219 | 181 | −1.28 ± 1.00 |
| Drill, both requested, only Bow ready | 23 | 27 | 42 | +0.50 ± 0.44 |
| Drill, both requested and ready, Drill earlier | 482 | 707 | 615 | −3.09 ± 1.11 |

With both requested and ready, the earlier slot activated in 3,361 of 3,361 cases **where one of the pair alone activated first**. Neither button was pressed one decision earlier in any of these cases. Mjolnir can precede both and some inputs produce no activation. The [intervention](KB05.md) includes those cases. Of the 181 student Drill openings omitting ready Bow, only one had no legal Bow button combination. No single Bow or Drill opening here was a locked hold.

Bow first showed ready at tick 64 in 2,966 student starts and Drill at tick 156 in 2,338. These are the modes of the first observed pre-step flags, including starts with earlier casts. A short game can end before either flag appears. Among student first activations, Bow activated 10 times and Drill 61 times without their own pre-step flag. The [simulator](../../../native/src/rollout/mod.rs#L12407) advances timers before scanning slots and applies further checks. Four ticks elapse per decision. These changes can explain why a flag does not predict every activation.

## Scope and reproduction

This is exploratory. The actors reached different states. A difference in activations alone cannot identify a difference in action probabilities on the same history or the value of changing an action. A useful next check would query both actors on each other's histories before the first activation, particularly when Bow first becomes available and Drill has yet to do so.

Run `python -B train/research/kit_cycle/kb04_readiness.py` from the repository root in the artifact venv, CPU only, CUDA hidden, one thread. The reader checks the frozen KB04 closure and all 36 tapes, reconstructs the 8,928 assignments and matches the original first-activation totals. A separate raw recount agreed on the timer and order breakdown. Three synthetic tests cover previous buttons, masks, crossing a timer threshold, unknown controllers, multiple activations and the cutoff.
