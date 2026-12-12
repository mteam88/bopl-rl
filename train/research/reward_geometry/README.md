# Does shaping pay substantially before the end?

**Almost never in these four archived streams.** Of 393,216 seat decisions (245 complete games plus four unfinished tails), 58 had nonzero nonterminal reward. Of those, 55 were exactly one decision before the terminal action, including 30/30 in the fresh pilots. Counting either seat once per world decision gives 46/49. Removing shaping changes the sizes of late signals more than it removes early supervision here. This is not a training comparison.

| Stream | Games | Positions in last 15 | Share of raw ΣA²: historical → outcome only | Raw A cosine |
|---|---:|---:|---:|---:|
| Fresh 48801 | 71 | 2.05% | 63.26% → 57.10% | .971 |
| Fresh 48802 | 82 | 2.29% | 54.26% → 47.23% | .970 |
| Mature 48801 | 48 | 1.43% | 53.33% → 39.30% | .927 |
| Mature 48802 | 44 | 1.33% | 56.41% → 39.18% | .923 |

[Source streams](../learn_audit/sample.py): two direct 24.576M pilots and two samples of **one** 142B EMA, zero-delay CPU self-play. The 142B policy was trained with delay. The collector chose the authored branch independently per seat, unlike the [trainer's joint draw](../kit_audit/README.md); no banks or scripts. These are not four independent training seeds. [Receipts](result.json) include SHA-256 of each cache and sidecar under `native/artifacts/rl/`, the recorded checkpoint hash (no model loaded), both 15/30-position windows, absolute and squared shares, and historical complete-game return EV `1 − Var(G−V)/Var(G)` pooled by seat decision. MC returns and payment counts cross row boundaries, never episode boundaries; only MC excludes unfinished tails.

- Historical rewards are [outcome + kill/death shaping](../../bopl_puffer.h) plus the recorded full-scale style increments. Subtract style and recover the unique allowed terminal outcome ±1 leaving an integer multiple of the sidecar kill coefficient; force zero off-terminal and check the same lattice. Both seats can lose, including timeouts. This repricing keeps the same critic predictions, actions, trajectories and γ; **not** what a retrained critic would output.
- Split by seat into 128-position rows. Cache `r[t], done[t]` follow action `t`, corresponding to native `rewards[t+1], dones[t+1]` (PufferLib `src/pufferlib.cu`, `puff_advantage_row_vec`, ratios and clips 1). No reward clamp in the [Bopl patch](../../pufferlib-bopl.patch). `A[127]=0`; for `t=126..0`, `A[t]=r[t]−V[t]+.995(1−done[t])(V[t+1]+.9 A[t+1])`. The last V bootstraps, but a terminal action at index 127 does **not** enter that row's GAE (six seat transitions, all fresh 48802). The embedded fixture checks terminal reset, discount, row end, and window edges.
- Last 15 means offsets 0 through 14 inclusive from the next terminal action **visible in the same row**, about one simulated second at four ticks per decision. Position denominator includes bootstrap positions; ΣA² denominator is all raw row advantages. No PPO normalization, sampling, ratio refresh, Jacobians or optimizer. Concentration is **not** gradient share, evidence of ineffective earlier actions, or a win prediction.

Reproduce with NumPy and the original pre-H01 caches and sidecars only. No game, GPU, or training:

```bash
set -o pipefail
H=train/research/reward_geometry
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n15 taskset -c 11 native/artifacts/rl/venv/bin/python -B "$H/audit.py" | diff -u "$H/result.json" -
```
