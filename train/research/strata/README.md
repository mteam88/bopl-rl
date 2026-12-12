# Stratified prioritized replay: historical CPU check

**Mechanism only, not a playing-strength result.** One independent draw per equal-mass CDF interval reduces duplicates within a minibatch while retaining each row's expected sample count. It is *not* sampling without replacement: a row spanning multiple strata can recur.

| Historical stream | Distinct rows / 48, IID → stratified | Seen over 4 minibatches | Variance reduction, HL projection |
|---|---:|---:|---:|
| Fresh 48801 | 40.49 → 46.57 | 56.28% → 59.69% | 49.57% |
| Fresh 48802 | 41.08 → 46.92 | 58.01% → 61.75% | 49.53% |
| Mature 48801 | 38.25 → 45.06 | 49.08% → 51.86% | 65.65% |
| Mature 48802 | 38.88 → 45.48 | 51.36% → 54.31% | 65.19% |

Uses the four [learn_audit](../learn_audit/README.md) zero-delay, self-play caches only. Fresh = two 24.576M pilots; mature = two streams from the same 142B EMA. Each has 768 × 128 seat decisions, shuffled by sequence (seed 2112) into four synthetic pools of 192 learner rows. We apply the fresh 192/48 recipe to **both**, not the mature trainer's historical batch layout. `result.json` also checks unshuffled seat-then-time ordering. Only the separate target precision check excludes unfinished games and last-in-row states: 0 of 384,620 targets exceeded ±2.5. This is not a measure of value prediction accuracy.

## Calculation and limits

First-pass GAE (γ=.995, λ=.9, ratios 1, last advantage zero), `p_i ∝ (Σ_t |A_it|)^.8 + 1e−6`. For `M=48`, draw `u_k=(k+U_k)/M` with **independent** uniforms, not one shared offset. Let `Q_ki` be M times the overlap of stratum k with row i's CDF interval. Thus `mean_k Q_ki = p_i`; IID uses `Q_ki=p_i`. For fixed row statistic z:

- Expected distinct rows = `Σ_i [1−∏_k(1−Q_ki)]`. Raise the product to the fourth power for four independent minibatches with unchanged priorities.
- Conditional variance of the minibatch mean = `Σ_k [(Q z²)_k − (Q z)_k²] / M²`. The table reports `1−mean_pool(var_strat)/mean_pool(var_iid)`. These are analytical sampling moments conditional on the caches, not estimates from repeated training seeds.
- HL projection = row mean of `V − centers·q(V+A)`, where `q` is the 21-bin HL-Gauss target in `train/bopl_v4.cu` (σ=.75 bin widths). This projects unscaled cross-entropy logit gradients onto the bin centers **if** the frozen predicted mean is the recorded V. It is one direction, not the network gradient. We use float64, not GPU arithmetic. No bank, refreshed values/ratios, PPO normalization effects, or optimizer steps are modeled. Expected draw counts do not imply unchanged normalized PPO updates.

## Reproduce from the repository root

Requires NumPy, SciPy and existing local caches; no game, checkpoint loading, GPU or training. The input digest hashes values, rewards, done in order as little-endian float64 C-order bytes. Only aggregates are emitted.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
H=train/research/strata
P=native/artifacts/rl/venv/bin/python
nice -n15 taskset -c 9 "$P" -B -m unittest discover -s "$H" -v
nice -n15 taskset -c 9 "$P" -B "$H/audit.py" | diff -u "$H/result.json" -
```

Sources: [Schaul et al., Prioritized Experience Replay](https://arxiv.org/abs/1511.05952), [Dopamine sum tree](https://github.com/google/dopamine/blob/1cba1f9ada33d018e6e0b24793a2095b6da8a0f6/dopamine/tf/replay_memory/sum_tree.py#L144-L171), [Flashbax sum tree](https://github.com/instadeepai/flashbax/blob/1bda7f1765a555f41814886e67f9560c9ea723ea/flashbax/buffers/sum_tree.py#L180-L210), [Farebrother et al., Stop Regressing](https://arxiv.org/abs/2403.03950).
