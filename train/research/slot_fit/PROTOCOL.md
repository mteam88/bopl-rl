# SF01 · Can a six-row fit retain request timing and slot coverage?

Offline screen only. No optimizer or mask change to production. No deployment, GPU,
new games, score, human data, evaluation panels or checkpoint export. Source data:
[the archived gradient taps](../gradient_probe/README.md), D0, FORM on, both seats.
Replay only the two fixed tapes through the unchanged collector to annotate strict
readiness and actual activation counters. Require exact parity with actions, masks,
raw output, residual, recurrent output and all saved outcome arrays. Do not use
reward, activation or value as fit targets. Exclude forced holds (the single-slot
filter does not operate there). Keep Bow release exclusions. No inventory means
no strict-ready bits. First own triple only; not an engine castability guarantee.

Fit once on 48801. Assess on 48802, a separate **development** trajectory, not
independent trials. B is the frozen 142B EMA; S0 copies 14/15 to all singles and
masks chords. Keep jump-only and idle unchanged. Compare:

* S0; S0 minus log(number of legal singles for this jump) as a diagnostic, not
  deployable with the current bias-free head.
* Uniform: collapse all legal requests per jump, split that probability uniformly
  across legal singles. Exact oracle preserves the four-way request × jump law.
* Priority: map each legal request to its first strictly ready pressed bit,
  otherwise its lowest pressed bit (same jump). Exact oracle preserves not only
  request × jump, but also the first-ready proxy including duds. Not actual entry.
* For each oracle fit the 6 × 512 rows of the existing bias-free button head by
  forward KL, holding other logits fixed. Tie the three rows per jump for Uniform;
  Priority has six independent rows. Minimize summed cross entropy + half squared
  distance of six rows to S0; full-batch FP64 L-BFGS, cap 150 iterations, precondition
  by the regularized feature Gram. Score FP32-rounded weights. No hyperparameter search.

Report mean total variation (TV) of request × jump, of the proxy outcome
(no request, dud, slot 1/2/3), and of the priority-projected button law. Report
probability of the recorded activating slot (either jump) on single-activation
rows, and actual sampled teacher vs strict-proxy agreement. Show early (<600
elapsed ticks), multi-ready and Bow-restricted splits. Also report joint TV after
projecting B's full button × aim law to priority singles, using the 14/15 aim
copies for all alternatives. The hold distribution is unchanged. Only consider
Priority as a replacement initializer if both mean timing and proxy errors fall
by at least half vs S0 on 48802 and joint TV falls, including the early split.
Even a pass says nothing about preserving future trajectories or winning. Low
support for alternative slots would still be a reason to prefer a different design.
