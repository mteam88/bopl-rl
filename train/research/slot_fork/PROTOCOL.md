# SC01 · Is a single button a faithful substitute for a chord?

Mechanism check only. [SF01](../slot_fit/PROTOCOL.md) used a first-ready proxy; this
checks what the engine actually activates, without fitting or scoring anything.
Two archived development tapes (48801, 48802), both seats of 142B self-play, D0,
four ticks, FORM on, original arithmetic. No real-time or human inference.

1. Use a private CPU evaluator. Require [SF01's exact replay](../slot_fit/replay.py),
   including annotation hashes, **and** same-action fork vs main parity on every
   joint step (observations, mask, telemetry, reward, style, ticks, terminal,
   timeout, overflow). No result if either fails. Don't touch the installed stack.
2. At every unlocked sampled request, vary one seat at a time. Freeze opponent,
   jump, aim and duration. Compare the observed three activation counters to each
   legal single, a no-request packet, a maximal legal chord and the pressed
   first-strict-ready single (lowest pressed on a dud). Reuse identical packets.
   No redecoding aim. Report non-request activation and locked counts too.
3. Primary descriptive quantities on **sampled chords**: among windows with
   activations, how often does no legal single match the full slot-count vector?
   How often does the strict rule fail? Report by tape and early (<600 ticks).
   Among single-activation requests, count cases with two or more different
   individually executable slots (single button uniquely activates that slot,
   no-request activates nothing); among those where the observed slot is one of
   them, how often did it skip a lower executable slot? Compare to maximal chord.
   Report alternatives creating activation where none happened; include all
   requests, not only changes. Correlated decisions, no significance test.

Even exact activation agreement need not preserve state, aim, ability release,
next inputs or utility. The best-matching single sees the future. This is not
an estimate of S0's effect, nor a reason to fund an interface trial by itself.
Runtime: CPU 8 nice 19, hidden CUDA, 600 CPU / 900 wall seconds, no panels.
