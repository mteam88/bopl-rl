# What reaches PPO on the first draw?

**Don't spend a standalone training arm on the bootstrap mask on this evidence.** The last action has no GAE target, yet centering gives it a coefficient. In these streams that is just **0.09–0.23% of absolute actor coefficient mass** across both β endpoints. Excluding it from both normalization and loss changes the signed coefficient vector by <0.8% in relative L1. This does not recover dropped rewards. The larger change is **where normalization gets its moments**.

| Stream | Last-15 share: raw A → native β=.2 → native β=1 (L1) | Bootstrap share β=1 | Mean L1, β=1 masked → pool | Priority / uniform variance |
|---|---:|---:|---:|---:|
| Fresh 48801 | 22.3 → 30.4 → 21.3% | 0.138% | .292 → .429 | .520 |
| Fresh 48802 | 19.0 → 25.2 → 18.3% | 0.120% | .356 → .483 | .611 |
| Mature 48801 | 17.9 → 25.0 → 15.5% | 0.226% | .204 → .335 | .358 |
| Mature 48802 | 18.2 → 27.6 → 16.8% | 0.180% | .209 → .352 | .388 |

At β=1, replacing masked minibatch moments with valid pool moments changes more than scale. After matching L1 within each minibatch, the relative L1 distance `Σ‖old − rescaled_new‖₁ / Σ‖old‖₁` is **26.2% and 20.3%** on mature streams (paired layout: 24.0%, 19.0%; uniform sampling control: 10.1%, 8.8%). Yet only 2.44% and 1.96% of original L1 reverses sign, on 9.5% and 8.6% of valid slots. The mature last-15 share of **squared** native coefficients falls from 56–61% to 32–37% moving β from .2 to 1. This is not simple exposure starvation: early and late behavior depends on replay correction as well as raw rewards.

**Decision test:** Keep priority sampling in place. Before training, replay frozen batches through the real actor and compare per-head and shared-layer gradients under masked vs pool moments, with a scale-matched control. If the difference mostly vanishes after projection, drop this lead. If it persists across checkpoints, test fixed learner moments against matched controls on independent full-game panels. Reconsider the mask alone if actual batches show appreciable bootstrap gradients or a larger missing-reward effect.

## Measurement

* `native`: mean and sample SD over all 96 × 128 sampled positions, including 96 zero advantages. `masked`: only 96 × 127 valid positions. `pool`: same priority draws and weights, moments over the **full 192 × 127 pre-draw learner population** (each row once). `uniform_masked` draws 96 uniformly with replacement instead. Per-draw coefficient, up to overall sign, is `(192 p_i)^(-β) (A_it−mean)/(SD+1e−8)/(96 H)`, H=128 or 127 as appropriate, invalid entries zero when masked. PPO ratio set to 1. [Puffer patch](../../pufferlib-bopl.patch) lines 3086, 3232–3240, 3451–3452, 3623–3628. No policy logits, clipping, entropy, Jacobians, auxiliary or critic gradients, optimizer or second minibatch. This is **not gradient mass or playing strength**.
* **Variance** is exact conditional mean squared error of *summed duplicate coefficients in original row × time coordinates* for β=1 with **fixed pool moments**, not native adaptive normalization. For target row `g_i = z_i/(192×127)` and count `K_i`, estimate `K_i g_i/(96 p_i)`; its expected value is `g_i`. Sum `||g_i||² (1/p_i−1)/96` over rows using binomial marginal variances. Ratio of means across pools. Fewer unique rows (63–71 expected per 96 priority draws) need not mean worse precision. It says nothing about variance after projecting onto shared parameters.
* Four [pinned caches](../reward_geometry/result.json), each 768 seat rows, 98,304 positions (97,536 valid). Full recorded rewards, [GAE](../reward_geometry/audit.py) γ=.995 λ=.9, ratios 1, historical CPU self-play at D0, no bank opponents. Mature = two streams of **one** delay-trained policy; fresh = two different direct pilots. Last 15 = offsets 0–14 from a terminal visible within the same row. Original A shares count each seat position once; coefficient shares divide pooled absolute or squared mass over **sampled slots**, duplicates included, before coalescing. Flip rates count strict sign reversals among valid sampled slots. SD and p95 describe synthetic minibatches, not uncertainty over policies.
* Apply the [mature D0 geometry](../mirror_train/trial.py) and [recipe](../response/run.py) to **all** streams, not each source policy's original training geometry. Shuffle each stream 32 times into four 192-row pools, one 96-draw first minibatch per pool (128 batches/layout/stream); replacement probabilities proportional to `(Σ|A|)^.8 + 1e−6`. Endpoints β=.2 and 1 share draws. Sensitivity layout keeps 64 same-world pairs + 64 singles per pool, not genuine historical matchups. No refreshed values or ratios, CPU float64, no attempt at CUDA RNG parity. Shuffles reuse trajectories; not independent evidence.

## Reproduction

```bash
set -o pipefail
H=train/research/replay_mass
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py() { nice -n19 taskset -c 7 native/artifacts/rl/venv/bin/python -B "$@"; }
py "$H/test_audit.py"
py "$H/audit.py" | diff -u "$H/result.json" -
```
