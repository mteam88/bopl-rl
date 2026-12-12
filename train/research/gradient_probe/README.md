# Does changing replay coefficients change shared gradients?

**Mostly a change of scale at the start of replay.** Don't spend a training arm just on masking the bootstrap slot. Don't attribute the shared [policy drift](../actor_drift/README.md) to the auxiliary losses or turn them off on the strength of an alignment plot. This is a local derivative test, not a trained-policy comparison.

## What changes at the last shared residual matrix

[Report](report.json). Each entry is the mean of 12 first draws, 48801 / 48802. Cosine and gain refer to the **raw policy** gradient on `ffn_out`. Distance is `||new − old||F / ||old||F` on a five-step Newton–Schulz **direction proxy for the combined gradient**. On each batch, direction-only matches the new policy gradient's Frobenius norm to the old one; gain-only rescales the old one to the new norm. Entropy, critic and belief stay fixed. Not an additive decomposition.

| Change | β | Cosine | Gain | Distance | Direction only | Gain only |
|---|---:|---:|---:|---:|---:|---:|
| Native → valid batch | .2 | .99998 / .99997 | 1.004 / 1.003 | .010 / .011 | .010 / .011 | .001 / .001 |
| Valid batch → valid pool | .2 | .99762 / .99809 | 1.795 / 1.754 | .238 / .230 | .092 / .096 | .213 / .206 |
| Native → valid batch | 1 | .99933 / .99975 | 1.005 / 1.000 | .022 / .019 | .022 / .019 | .002 / .001 |
| Valid batch → valid pool | 1 | .97565 / .97332 | 1.725 / 1.690 | .235 / .241 | .146 / .170 | .163 / .160 |

At full importance correction direction matters more. If revisiting moments, first check persistence with refreshed values, actual mixed-bank rows, training precision and optimizer state; require a scale control. The [coefficient study](../replay_mass/README.md) measured changes before this projection.

* At β=.2 mean native raw FFN gradient norms are .221 / .248 policy, .102 / .112 critic, .0108 / .0121 belief and .000163 / .000165 entropy. Full vs leave-critic-out transformed cosine .562 / .568; leave-belief-out .973 / .969. The actor matrix's **policy** norms are .0855 / .0935 aim, .0699 / .0666 buttons and 4.01e−11 / 2.00e−14 hold. Only 5 / 7 batches respectively clear 1e−15 for hold comparisons out of 12 per stream. Don't interpret hold cosines as learning potential.
* Cross-stream cosine of mean raw policy, critic and belief derivatives: .108, .659 and .936. After transforming each combined gradient then averaging, cross-stream cosine is .113. Compare each stream's mean descent direction to each of two [archived D0 changes](../belief_probe/README.md) after 12.288M learner decisions: full transformed .129–.172, omit belief .049–.086, policy alone −.010 to .010. The historical changes have cosine .501 with each other. These first draws do not explain the historical trajectory or tell us whether it was good.

## Construction and limits

Private native CPU tap: collect the two existing **same frozen 142B parent** D0 sampled self-play streams again, 98,304 seat positions each, training arithmetic, FORM on, no banks. Require exact agreement on all cached arrays. Preserve the recurrent output, residual output `y`, privileged targets, decoder, masks and sampled actions. Reconstruct the decoder and the residual branch in FP32; worst absolute errors across both streams for `y`, raw actor and value are 2.10e−5, 9.16e−4 and 5.49e−6. No differentiation through earlier recurrence.

Use the first three unpaired shuffles in [replay_mass](../replay_mass/audit.py) (2112 split, 2113 draws). Each shuffle makes four 192-row pools; 96 prioritized replacement draws per pool, 128 positions/row. The shuffles **reuse trajectories**, not new replicates. γ=.995, λ=.9, α=.8, ratio 1. Compare sampled 128 positions against 127 valid positions, then 127 with normalization moments from the full pool. At the selected button's conditional Fourier aim, apply masked joint score, initial entropy .0005 × (.015, 1.2, .2), no free-row adjustment, .5 HL-Gauss and .25 belief MSE. These are probe assumptions, not verified historical coefficients. See [decoder](../../bopl_v4_eval.h#L332), [learner](../../bopl_v4.cu#L2112), [PPO](../../pufferlib-bopl.patch#L3232) and [scaling](../../train.py#L1940). Fresh zero momentum per draw, no BF16, stale replay, clipping, weight decay or AdamW actor steps. `direction` uses negative mean gradients or negative means after per-batch transformation; sensitivity triples are cosine, gain, distance. No policy updates or match estimates.

## Reproduction

From repo root with the pinned artifacts and no BOPL environment overrides. `collect.sh` is only for an **absent** tap directory with matching native inputs and toolchain. It refuses to overwrite it. Keep local arrays and libraries out of git.

```bash
set -eo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
D=train/research/gradient_probe
py() { nice -n19 taskset -c 7 native/artifacts/rl/venv/bin/python -B "$@"; }
# nice -n19 taskset -c 7 bash "$D/collect.sh"
py "$D/test_probe.py" -v
py "$D/probe.py" | cmp "$D/report.json" -
```
