# SF01 · Six button rows cannot be assumed to preserve the policy

**Closed, failed the [screen](PROTOCOL.md), 2026-12-12.** Do not initialize HS01 with either fit. No checkpoint exported. This tests one finite optimization recipe, not whether a suitable policy exists.

Replayed two archived trajectories of 142B EMA self-play (both seats, D0, repeat four, Rust FORM on, writer 112). Actions, masks, raw outputs, recurrent and residual features and all saved collector arrays matched. Each tape has 49,152 joint decisions. Fit on 48801; evaluate once on the separate **development** tape 48802. No reward or activation label used in fitting. The [report](report.json) embeds the annotation receipt and source hashes. Both FP64 L-BFGS fits reached the 150-iteration limit, not convergence. No retuning.

S0 maps every single-slot request to the all-buttons logits for that jump and masks chords. The Priority fit replaces six button rows with the trunk frozen. It tries to reproduce the first strictly ready pressed slot (lowest pressed if none ready). All variants still copy the 14/15 aim blocks. Uniform here spreads request mass over **all legal** singles, unlike the [ready-uniform projection](../slot_projection/README.md).

Mean total variation in percent of probability mass. Timing is request × jump, proxy is no request / dud / first ready pressed slot, joint is priority-projected button × aim. Lower is better.

| 48802 | Decisions | Timing S0 → Priority | Proxy S0 → Priority | Joint S0 → Priority |
|---|---:|---:|---:|---:|
| All | 98,304 | 2.039 → 2.056 | 4.130 → 3.985 | 5.714 → 5.519 |
| Before tick 600 | 12,170 | 2.148 → 1.600 | 3.576 → 3.185 | 5.799 → 5.838 |

Neither timing nor proxy error halved; early joint error rose. Even the exact Priority button oracle leaves 1.952% joint error overall with copied aim. Probability of pressing a ready slot is 3.936% for B, 2.002% for S0 and 2.293% after fitting. This is **not** probability of activation. In 1,014 single-activation windows, the recorded request's proxy agreed only 789 times; 51 further windows had multiple activations. `activation_slot` measures probability of selecting the recorded activating slot, not what the simulator would execute. See [the native intervention](../slot_fork/README.md) for that distinction. No scores or human inference.

## Reproduce on the pinned host

From repo root, no inherited BOPL overrides, no PAUSE, use a new directory:

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 NVIDIA_TF32_OVERRIDE=0 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
cpu() { taskset -c 8 nice -n19 native/artifacts/rl/venv/bin/python -B "$@"; }
d=train/research/slot_fit; w=$(mktemp -d)
cpu "$d/test_fit.py" -v && cpu "$d/replay.py" "$w/trace" &&
  cpu "$d/fit.py" "$w/trace" > "$w/out.json" && cmp "$w/out.json" "$d/report.json"
```

Annotation receipt SHA-256 `a1de412a9721b1e03f25726f226c899bf6fe1960c0edef1db9ffb0bf32d9e274`; report `a17c61ab80d7c5e439f4ebcade7a1587823936b56181a304779a3b174b3786c4`.
