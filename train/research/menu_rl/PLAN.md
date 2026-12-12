# M00 · Is whole-game learning on the sampled menu plausible?

Development diagnostic **not a strength test**. Freeze before collection. D0, repeat four,
142B EMA, X01 single-seat belief gate and diverse proposal, training Rust build, FORM_BODY on,
legacy flags, 10,800 tick cap. No forks, teacher queries or second row in candidate inference.
The structured observation itself is not public-equivalent. No changes to live or GPU paths.

- 124 permuted maps, X01 mix (70B mirror & W5 stress), fresh fixtures and independent policy
  seeds. One alternating seat per fixture balanced by track, both tracks per map. Two responsive
  games per fixture with same exogenous tapes, independent selector draws keyed by decision.
  **496 games, 248 pairs, 124 map clusters**, include every tie and zero-trigger game.
- Start from constant historical D override fraction 36009/65017 and uniform alternative.
  Logistic gate, shared conditional softmax; 24 parameters. The sampled menu is held fixed
  for the score derivative. No base actor log likelihood in the loss. Use actual terminal
  signed W/D/L (+1/0/−1), γ=1. Never divide an episode's gradient by its length.
- Compare gradients per fixture: mean of two full return × score sums; subtract frozen
  pre-choice proxy at each decision (primary); or each twin's terminal result as the other's
  baseline, i.e. (r1−r2)(S1−S2)/2. No centering by outcomes of one's own batch.
  Compare map trace variance, energy share of top 10% of maps, and estimated squared signal
  less variance of mean. Negative noise-corrected estimates are allowed. Report score and
  trigger skew. Not 100k independent trials.
- Freeze one damped natural step from first 62 maps (proxy baseline, damping .01 per root,
  exact conditional Fisher, empirical forward KL ≤.005 nats per eligible decision), project
  independent remaining 62 map gradients onto it. Report held-out directional derivative and
  95% map bootstrap (10k PCG64 81671999); split out gate/rank descriptively. This local
  derivative is NOT the gain of taking a finite step. No selecting a winning seed, estimator
  or new split by its validation return. If the derivative is unresolved and noise dominates,
  don't commit to a large terminal-only training run without another variance reduction idea.
- One low-priority CPU, 1,600 process CPU seconds including smoke, no GPUs/cloud. No peeking
  or extensions. Preserve full menu arrays privately, SHA check before analysis. Start at repo
  root: `taskset -c 8 train/research/menu_rl/run.sh --smoke`, retain the printed pin, then
  `taskset -c 8 train/research/menu_rl/run.sh --pin PIN` once. Require `menu00/done.json`.
