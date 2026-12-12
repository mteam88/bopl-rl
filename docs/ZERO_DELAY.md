# Zero delay and shared action outputs · 2026-12-12

Use **zero artificial observation delay** for new training. Keep the original action head by default. Short continuations had a small head-to-head edge at zero, but didn't establish that more training beats simply playing the original 142B checkpoint at zero. No human-strength claim or Mac promotion.

## What changed

- `train/train.py` defaults to `--learner-delay 0` (also for `--init-weights`). Resumes retain the old setting and reject a mismatch. Use `--learner-delay 9` for the old control. The decision interval is still four simulation ticks. A nine-tick history buffer can exist for frozen banks without delaying the learner. Own snapshots inherit the learner delay; frozen opponents with metadata keep theirs.
- GPU evaluation and scorecards follow each checkpoint. `--delay-a` and `--delay-b` override that for controlled comparisons. The native player and CPU evaluation support zero and nine; GPU evaluation also supports one and five. The historical league rating condition remains nine ticks to keep its payoff matrix comparable. Old checkpoints were not rewritten.
- Elastic workers and coordinator now share an explicit delay, including saved metadata and resume validation. Start a fresh run tag to change delay; old coordinator states default to nine. Tested locally, not on Modal.
- `--shared-actor` is opt-in for v4 Muon-AdamW with separate critic, four Fourier harmonics and conditional aim. The existing 16 combinations and masks remain legal. For each hidden coordinate we add zero-initialized residuals shared by the jump and slot bits (plus a common aim term), with normalized ±¼ signs. Adam steps on the projected gradients fold back into the actor matrix, retaining the same inference format. This tests additional shared updates, **not** explicit ability selection, slot equivariance, a changed hold rule or learning from scratch.

## Design

Local RTX 5070. All six runs started from 142B EMA `b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e`. Seeds 12201 and 12202 each ran original at nine, original at zero and shared at zero. Each got 12,288,000 learner decisions (500 updates, 1,000 minibatches), fresh optimizer, no EMA, same FP32 settings, reward, 111-map curriculum, league/mirror/scripted mix and 30% authored kit component. No new pool snapshots during these short runs. Equal learner decisions, not equal wall time.

62,000 scored games and 1,200 additional diagnostic games. Default: 124 maps, random kits with replacement, paired seats and exchanged kits, 10,800-tick cap. Pinned kits stay with their assigned policy. Score = (wins + ½ draws) / games. Approximate 95% intervals use the standard error of pair means or matched pair differences. Shared scenarios match map, kits, seed and seat, not necessarily later RNG draws. Intervals are conditional on the tested checkpoints; they don't measure variation across future training runs. Secondary comparisons are exploratory.

## Results

| A vs B (training condition @ play delay) | Games | A score, 95% interval |
|---|---:|---:|
| Zero @0 vs nine @9, initial | 4,000 | 51.56% [50.22, 52.90] |
| Same, fresh scenarios | 6,000 | 51.10% [50.02, 52.18] |
| **Pooled** (5,049 W / 4,792 L / 159 D) | **10,000** | **51.29% [50.45, 52.12]** |
| Parent @0 vs parent @9 | 6,000 | 50.70% [49.62, 51.78] |
| Zero @0 vs parent @9 | 6,000 | 50.64% [49.56, 51.73] |
| Zero @0 vs parent @0 | 4,000 | 50.79% [49.47, 52.10] |
| Zero @0 vs nine @0 | 4,000 | 50.53% [49.24, 51.81] |
| Zero @9 vs nine @9 | 4,000 | 49.40% [48.11, 50.69] |
| Shared @0 vs original @0, both continued | 4,000 | 50.18% [48.90, 51.45] |

The primary score was 50.81% and 51.76% by training seed, 51.77% pooled if all sudden deaths count as draws. Against parent @9, extra zero-delay training added −0.06 percentage points [−1.58, +1.46] over just switching the parent to zero. Sharing reversed sign across seeds (51.95%, 48.40%).

**Game length:** for the same two original-head continuations on matched scenarios, switching both from nine to zero increased sudden death (episode tick ≥6,960) from 37.35% to 44.65%, +7.30 points [5.66, 8.94]. Median duration rose from 40.24 to 68.44 seconds. This measures longer games, not intent to stall.

**Common opponents:** none of these exact weights appeared in the continuation pool. Against the same-lineage 70B EMA at nine (4,000 games/arm), nine / zero / shared scored 55.00 / 56.43 / 57.05%. Against growth-blink W2 and grapple-hazard W3 at nine, each cycling its four training kits (1,000 games per specialist per arm), scores were 53.08 / 52.18 / 51.68%. Zero minus nine: +1.43 points [−0.38, +3.23] vs 70B, −0.90 [−3.44, +1.64] vs specialists. Shared minus zero: +0.63 [−1.14, +2.39] and −0.50 [−3.02, +2.02]. No clear transfer win.

**Slot order:** identical weights on both sides, Roll/Beam/Platform vs Beam/Platform/Roll (2,000 games per arm). Roll-first scored 38.25% at nine, 39.28% at zero and 38.83% shared. In the extra probe games, after three decisions without ability inputs, with all three slots visible, ready and inactive and every combination legal, 3,220/3,351 original and 3,153/3,287 shared presses used multiple ability buttons. These are presses, not activations.

**Holds:** zero picked a longer hold only 3 times in 10,507,181 free decisions in the pooled matchup. On 14 recorded games, the reconstructed policy picked the minimum 4,144/4,144 times (4,058 button matches to recordings). In all 96 recorded Bow presses with a following decision, the reconstructed mask forbade repeating Bow then. The forced release is Bow-specific; a chosen long hold locks buttons across decisions for any ability. The evidence motivates a fresh comparison of direct slot choice and renewable holds, with unchanged reward, not a reward for looking human. Judge by wins and sudden deaths.

## Reproduction and checks

With the local game library, dependencies and checkpoint pool installed, run `bash train/research/zero_delay.sh native/artifacts/rl/zero_repeat` from the repo root. Use `eval/gpu_eval.py --fp32` on the final checkpoints. For seed index i = 0, 1, the pair counts / seed bases are: initial 1,000 / 1283250+2000i; confirmation 1,500 / 2283250+3000i; 70B 1,000 / 3283250+2000i; probe 300 / 4283250+1000i; order 500 / 5283250+1000i with kits 16,28,14 and 28,14,16; specialists 250 each / 6283250+1000i and 6293250+1000i. Use 512 parallel slots (384 for probe and specialists). Local `native/artifacts/rl/zero_ab/` contains commands, model configs, per-game JSONL, `stats.py` and `summary.json`.

The CUDA residual matched an explicit PyTorch projection for eight clipped/unclipped updates at widths 33 and 512 (max weight error <2e−9, hold rows unchanged). A default zero run resumed at the same delay. Native Linux agent vs simulator: 1,657 decisions across seven games, zero mismatches. No live Mac test of these continuations.
