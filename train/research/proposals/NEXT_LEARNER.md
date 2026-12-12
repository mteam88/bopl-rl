# BCV01 · Can we learn from the buttons we didn't press?

**Proposal, not a result or a launch.** I would spend CPU time, not another scratch billion, on a variance test. [H01](../horizon_audit/RESULTS.md) did not establish a benefit from changing which buttons exist. At the mature parent the [shared FFN policy derivatives](../gradient_probe/README.md) agreed far less across two streams than the critic derivatives (.108 vs .659 cosine); this motivates, but does not establish, a noisy learning-signal problem. [M00](../menu_rl/REPLAY.md) tested a pre-choice scalar baseline for a different, terminal-only selector. Do not reuse its proxy or ground truth at play time.

## One change: conditional-action control variate

Keep the D0, repeat-4, legacy generalist. Fit a training-only detached linear map from normalized residual features `y` to **16** predictions `q_b` of raw GAE conditional on the button chord, marginalizing that chord's aim and hold. Fit only the sampled column on earlier rollouts. Don't backpropagate into the trunk or use q to choose moves. For a fixed on-policy batch distribution with unnormalized advantage A, joint score S and masked button probabilities p, compare

```
G  = A S
G' = (A - q_b) S + grad_theta sum_j p_j stopgrad(q_j)
```

The add-back is exactly `p_j (q_j - dot(p,q))` in each legal button logit and zero in other logits: conditional aim and hold scores have mean zero. No assumption that q ranks actions correctly is needed for the expectation identity; poor q can *increase* variance. Never report a reduction in gradient norm alone as success.

## Cheap rejection before CUDA work

Use the pinned [gradient taps](../gradient_probe/collect.py) and [decoder](../gradient_probe/probe.py), no simulator calls. Fit on 48801 only, fix q, assess on 48802 only. Each stream is 49,152 joint decisions, not 98k games. Use the existing 127 valid positions per 128 and original GAE. One fixed ridge fit: unit-L2 y plus intercept, each column minimizes summed squared error plus unit squared coefficient norm. Compare with q=0 and the identical one-output state-only fit. Validate masked exact cancellation by summing all legal actions on tiny fixtures; compare the analytic implementation to autograd. No tuned feature search.

Primary: covariance trace of **summed per-game actor-matrix gradients**, not per-decision scores. Combine both seats, exclude incomplete end games from this screen, use paired game resampling (10k; bootstrap the ratio with common indices). Estimate by centering game vectors, not by counting actions as replicates. Gate on ≥15% lower trace vs unmodified and strictly lower than state-only, with upper 95% paired bounds for both ratios below one. Report `ffn_out` separately and reject a point increase. This is only a conditional development filter: 44 completed validation games, one model and no banks. A pass also requires lower variance under synthetic first-draw replay using the [replay audit](../replay_mass/audit.py); repeated redraws are sensitivity checks only. Budget one CPU core, 20-minute cap, zero GPU; stop if inconclusive.

## Don't implement the naive estimator

Puffer's policy term is prioritized, normalized and clipped. Subtracting q from `adv` inside PPO changes the target, priorities and clipping. Instead leave PPO unchanged and add **only** the zero-mean difference above, divided by an advantage scale fixed from earlier data. In the replay correction use `1/(N p_row)` (primary rows only), **not** the annealed native importance power; reweight the sampled subtraction by the *unclipped* current/behavior joint probability ratio, not the analytic add-back. Skip bootstrap slots. Check tail variance; don't silently clamp and retain the identity claim. Exact cancellation is for a fixed policy and independently fitted q, not adaptive same-batch updates, imperfect behavior ratios, clipping the aggregate gradient, or Muon. First GPU prototype: first minibatch only, freeze the sidecar before the rollout and update for subsequent rollouts, account for async lag. Test full support, gated heads, masked rows and old/current consistency before training.

[Decoder](../../bopl_v4.cu#L2090) already has y; the output map is 8,208 coefficients, no player ABI change. [PPO](../../pufferlib-bopl.patch#L3228) already computes the sampled joint log ratio and masked logits. Inject before Fourier projection; explicitly gather [row probability](../../pufferlib-bopl.patch#L3619) and leave critic, entropy, replay priorities and returns untouched. Pin private builds. Do not modify an active experiment.

Only after both gates: paired 6 disjoint worker-seed blocks × 2 arms × 12.288M warm-start decisions = 147.456M decisions (~10 minutes **training only** at 250k/s, before compilation, startup and evaluation). Apply the [existing seed-level transfer and stall gates](../paired_score/README.md) to a fresh matched development tape, frozen opponents never trained against, balanced seats and slot orders, both sides D0. A pass earns independent longer replication, not a human-strength claim. A null short run is a stop for this allocation, not a theorem about variance reduction.
