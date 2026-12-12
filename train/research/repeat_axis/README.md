# RA00: can a repeat/release choice survive a second rollout?

**Design + mechanics only, 2026-12-12. No scored trial authorized or run.** I would not buy a full match experiment or train this on the basis of longer holds. A cheap test can first rule out useful short-window *selection* if counterfactual opportunities are too rare. This would not falsify temporal exploration during learning, delayed effects, different skills, or stronger checkpoints.

## Intervention

Given the previous nonempty button slot on **the immediately preceding decision** (no tag effect after idle), pool its two legal button outcomes, with and without jump. Let their total probability be `p` and the current tag be `s ∈ {−1,+1}`. Shift that mass to `p + s · .95 · min(p,1−p)`, preserving relative odds inside each group. At p=0 or 1 do nothing. Sample all buttons, then conditional aim; never rewrite, force, or latch an action. The jump marginal may move under one sign. If the agent changes slots the next tag acts on the new slot. This tests a *mode*, not uninterrupted holding of a particular skill. Even at flat logits the high-tag probability of eight consecutive renewals is only `.4875^8 ≈ .0032`.

* **P**: `++++++++` or its complement for eight decisions (32 ticks), then raw through decision 64, inclusive.
* **I**: independently signed schedule of length eight or its complement, oriented so first sign is +. Draw one pair per root and hold that pair fixed across the two evaluation tapes. A uniformly chosen member over random schedules has iid tags. Keep all schedules, including accidental persistent ones. Same raw suffix.
* **R**: raw throughout. Opponent always raw and responsive. Both seats get fresh, independent action Gumbels at each time on each tape. Within a tape share those Gumbels across all candidates even after actions diverge. Simulator random state comes from the same prefix, not an independent world per tape. All actions recondition on their own history.

On **any fixed row** a fair sign mixture is exactly raw, including the joint action law. P and I have the same expected conditional entropy given a fair tag on that row. This avoids the [earlier flat-logit mismatch](../repeat_prior/README.md), **not** endogenous histories: in closed loop a persistent sign is no longer fair conditional on later states. Hence include R and compare *selection gains* rather than just selected outcomes. This differs from uniform action resampling: the counterfactual is repeat-vs-release tendency, not two arbitrary action sequences.

## Smoke receipt

[smoke.py](smoke.py) has no scoring path, no reads of wins, rewards, labels or evaluation data and no shared build. It pins the three existing libraries and both weight/sidecar pairs to the historical `repeat_prior/report.json` hash entries. Fresh CPU self-play fixtures only: `renew_ab/direct_{12401,12402}` raw at 24,576,000 learner decisions from scratch; flags 5, AR aim, zero delay, four ticks per decision, Rust form export, single life, historical style, 10,800 ticks. CPU FP32 fast path, not an assertion of GPU or live parity.

Sample one map uniformly over training maps. Use the training episode-level kit switch (30% independently sampled and permuted authored kits for each seat, otherwise iid slots with replacement). Draw a target age uniformly from decisions 1–96. Use the first nonempty target-seat button at or after that age, through age +31 inclusive; fork **after** that action. Skip if not reached alive. Conditioned on eligible opening opportunities; no claim of actual spell activation or representative whole-game states. Smoke target seats alternate and its source, sign and rollout RNGs are disjoint streams under key 51182200. World seeds start at 408000000, second panel +1000. Recreate each root by resetting the exact lineup, map and seed, replaying both players' prefix actions and restoring both hidden states. Check observed header, players, rows, masks and recurrent bytes on every restart. This is an observable parity check, not a proof of internal clone identity.

[timing.json](timing.json): 8.99 CPU s incl imports; 6 roots per panel, 681 total source steps, 144 exact root restarts (8,172 replayed joint steps), 9,216 rolled joint steps incl 24 duplicate continuations. All duplicate traces agreed byte-for-byte on actions and the checked state digest at every step, P/I initial decisions matched by sign, and opponent first actions agreed. Mixture checks passed on all roots and 1,024 synthetic rows including extreme logits. No scores or per-branch outcomes saved. Smoke fixtures are permanently excluded from any test.

## Proposed estimand, pending review

For a fresh root let `Y` be 1 for target-seat victory, 0 for defeat, .5 for draw, timeout or no terminal within 64 decisions. This is a **4.27-second net decisive-outcome proxy**, not win rate. No critic, shaping, extrapolation or survivor conditioning. For X in {P,I}, define `d_X,t = Y_X+,t − Y_X−,t` on tape t=A,B. Choose the better sign on A and evaluate on B, and vice versa. A tie selects fairly (analytically averaged). The gain over a fair sign from that same pair is exactly

```
G_X = [sign(d_X,A) d_X,B + sign(d_X,B) d_X,A] / 4.
```

This is **one noisy planning draw**; it neither grants hindsight on the evaluation tape nor proves a policy can learn the choice from its observation. A state-aware oracle or more simulations are different estimands. Tapes are independent conditional on the root and schedule, not independent fixtures. The two cross-fit directions, seats, forks and decisions do not inflate sample size.

### First, try to kill it

Proposed useful minimum: **+0.5 percentage point** expected G_P in *each* panel (one extra neutral→win per 100 eligible windows, or equivalent). This is a screening threshold, not a human-strength claim. `G_P ≤ ½ · 1[d_P,A ≠ 0 and d_P,B ≠ 0]` on every root. Therefore, if the probability of this necessary event is below 1%, the target is impossible for this mechanism. A first-tape tie permits skipping B exactly. No need to run I or R, train, or select extreme roots. This is a one-way rejection test: many events do **not** imply a useful gain.

Proposed fixed-size screen **only after review**: 1,200 eligible independent fixtures per policy (one root per episode, iid fair target seat chosen before the prefix; fresh disjoint setup, world and action seeds frozen before measurement). Log attempted, eligible and skipped counts; cap attempts at 1,600 per policy. If a panel fails to fill or hits a runtime/error cap, no inference there. Do not peek or extend. At most **5** necessary events among 1,200 rejects `q ≥ .01` by exact binomial lower tail (`.01990` at the boundary; .025 allowed per panel, Bonferroni simultaneous 95%). If either panel rejects, drop this proposal as a reproducible opening selector. If neither rejects, merely inconclusive. Rejection probability per panel at hypothetical q=.002 is 96.45%; at q=.005 only 44.53%. These are design scenarios, **not** estimates. At 400 roots only zero events would reject, with 44.90% power at q=.002. Don't run both sizes sequentially.

### Only if warranted, a separate positive test

Use independent fresh roots, both policies separately. Require G_P ≥ .005 in point estimate, positive `G_P − G_I`, and positive selected P minus R (`G_P + mean(Y_P± over both tapes) − mean(Y_R over both tapes)`), with lower confidence bounds above zero for all three in both panels. This is a conjunctive advance rule, not license to cherry-pick among comparisons. Include unselected pair means, terminal and timeout shares, and conditioning rates. Freeze sample size and an independent-root bounded-mean inference method before any positive test; the Gaussian approximations below are **not** an analysis protocol or a claim of joint power. No checkpoint promotion without separate complete-game and external validation.

## Cost and power

[power.py](power.py) uses slower-panel component timings: .0474 CPU s/source, .00340 s/reset plus replay, .779 ms per joint continuation step. Projections ignore failed source attempts, scoring overhead, parity duplicates and runtime variation; they charge all suffixes to cap. A 1,200/policy P-only screen needs ~6.16–10.41 CPU min total depending on A ties. The full two-tape, five-candidate 64-step design costs ~.580 CPU s/root (15.46 CPU min for 800/policy), vs ~21.1 CPU s/root if budgeting every continuation to a full 2,700 decisions (~9.38 CPU h for 800/policy). No scaled run here.

For an individual root contrast, normal-approximate MDE vs zero at 80% marginal power and one-sided α=.025 is `2.802 · SD / sqrt(n)`. At 800/policy and assumed SD .10 or .20 this is **.99 or 1.98 pp**; detecting .5 pp instead needs ~3,140 or 12,559 roots per policy (~1.01 or 4.05 CPU h total for local windows). For `G_P−G_I ∈ [−1,1]`, worst-case SD 1 yields ~314k/policy. Sparse outcomes can invalidate normal power planning; no observed SD here. A 15-minute budget cannot promise a convincing positive answer. Use the bounded necessary-event screen or stop, rather than underpower a win claim.

Run from repo root (stdout is timing JSON, not a score):

```sh
D=train/research/repeat_axis
env -u PYTHONOPTIMIZE -u PYTHONPATH CUDA_VISIBLE_DEVICES='' nice -n15 taskset -c 11 native/artifacts/rl/venv/bin/python -IB "$D/smoke.py"
env CUDA_VISIBLE_DEVICES='' nice -n15 taskset -c 11 python3 -IB "$D/power.py"
```
