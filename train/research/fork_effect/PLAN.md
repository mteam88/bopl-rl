# E00 · how short can an informative fork be?

Development only, post-M00, before fork labels. Test a necessary premise of learning a compact
forward model: does choosing by the exact one-step successor's reward + V improve the **other**
draw's six-decision reward + V over keeping the raw action? Not a match-score test. Both draws
reuse a privileged critic, 142B opponent model and exact hidden state; shared bias survives.
Neither training nor inference on a new policy is part of this measurement.

- Reproduce every [M00](../menu_rl/PLAN.md) history, using the same training simulator and
  FORM_BODY=1, delay zero, repeat 4. `PCG64([81673000,game_index])` samples min(eligible,64)
  eligible **indices** uniformly without replacement in each game, sorted. 16,181 menus.
  Never condition sampling on outcomes. Both twins share proposal and shadow RNGs at matched
  decisions; they are not independent. Save lag 1/3/6 one-seat body, slot and geometry features
  from the actual trajectory, not a counterfactual, zero with missing flag at the start.
- Four original options, shared within-draw policy randomness as R01, keys +2/+3. No actual rival
  packet. Bootstrapped discounted Q after 1,3,6 decisions; absorb terminals, no further reward.
  Also save proxy-leaf Q, accrued reward, terminal/timeout, signed result, elapsed ticks, overflow,
  player-anchor displacement, deaths and slot activations. These are offline **labels** only.
  Require exact Gate six-step scores, terminal and overflow counts on every eighth retained menu
  starting with the first per game. Check both seats, permutation, repeat and rival packet poison
  on discarded smoke. Demand exact replay, eligibility, observations, menus, masks and y.
- First argmax on A at each depth scored by B at depth six; average with converse. Primary is
  depth one vs raw, averaged within game then equally over **all 496 games**, zero if no roots.
  Secondary matched uniform = keep raw when selector does, else expected uniform over nonraw.
  Compare depths, tracks, and eligibility-weighted estimates. Paired map-cluster percentile 95%
  intervals (10k PCG64 81673999); pointwise, descriptive except primary. Report proxy-only and
  accrued-reward-only selection vs the same privileged six-step target as sensitivity checks.
- If depth one fails positive lower bound vs raw, deprioritize the one-step surrogate; if six
  also fails, revisit the teacher objective before distilling. Passing is **not** evidence of
  learnability or winning. For subsequent learning reserve the last 31 map groups for comparison,
  first 93 for training; do not select splits by performance. New worlds, policy tapes, whole
  games vs raw and timing-matched random control required before considering promotion.
- One low priority CPU (8), 2400 CPU seconds including source check and smoke, excluding build;
  progress only until fully checked. `run.sh --smoke`, then once `run.sh --pin PIN`. No overwrite.
