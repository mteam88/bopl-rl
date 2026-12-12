# Fixed-weight actor parity on development histories

**B01's FP32 assertion can fail from matrix layout alone on CPU. The 248-row CUDA failure is not resolved by this result.** The separate train-vs-deploy precision effect is larger than these FP32 differences. No games were scheduled, scored or retried. [Machine-readable report](report.json) · [preflight](parity.py) · [replay probe](probe.py).

## Fast evaluator vs reference: same input, same prior hidden state

B01 journal invocation `21de4e50071a468384d1c88590644ded` names `actor_b.act`, before scoring. `2/68696` is two elements out of 248 × 277 **decoded** logits, both aim bins (107–108), maximum absolute delta 0.0002520084. [Horizon preflight](../horizon/panel.py#L194) compares `FastV4Actor.act` against `PolicyV4.step_raw` + `game_logits` with the same state and sampled button. It checks logits before the hidden state, so the log alone cannot establish state parity at the failure. The comparison does not involve the C shim, different button choices, or the trainer's BF16 kernels. [D01](../defense/trial.py#L107) and [KX01](../kit_transfer/kit_transfer.py#L238) use the same 248-slot FP32 eval implementation; their `rsp.preflight` is a resource/environment guard, not this assertion. This is a shared question, not evidence their scores are wrong.

On 4,144 reconstructed snapshots, hold the incoming Fast FP32 recurrent state fixed per row. Replay the actual CPU Fast sampler path at unit temperature with local generator seed 20261212; provide its sampled button to the reference and controls. Match masks exactly. Use `atol=2e-4, rtol=2e-5` and count **all** violations instead of terminating. Pad only the final batch with copies of the last row; discard those outputs. The two batch sizes need not draw the same combos.

| CPU batch | Failing decoded elements / 1,147,888 | Rows affected | Max abs | Hidden failures / 2,121,728 |
|---|---:|---:|---:|---:|
| 248 | 0 | 0 | 0 | 0 |
| 1 | 1,885 (all aim) | 404 | 0.001099 | 0 |
| 1, actor matrix as strided transpose | 1,776 | 386 | 0.001030 | 0 |
| 1, **all** GEMM transposes as views | 0 | 0 | 0 | 0 |
| 1, reference decoding the Fast raw row | 0 | 0 | 0.000122 | — |

At batch 1, Fast vs reference max TV was 0.00006385 for sampled conditional aim and 0.00007960 for buttons, no argmax flips. All-view control is exact even **before** Fourier decoding. Changing only layout, not weights or model equations, removes the CPU discrepancy. This implicates numerical order upstream of the decoder; it does not isolate a specific CUDA kernel. No GPU was used. No failing B01 state was loaded.

**GPU isolation recommendation:** separate non-scoring canary, frozen development snapshots only. With the exact device, libraries and FP32 flags, batch 248, preserve the incoming state and sample once. Compare raw row, updated state and actual sampler inputs, including masks. Decode a shared Fast raw row with both decoders. Toggle just the actor transpose, then all pre-transposes as in [parity.py](parity.py); use FP64 on discrepant rows to check which implementation is closer. Record allowed distributions (including all conditional aims), not just worst logit. Save first differing input/state and index, check repeats and nonfinite values. Do not relax a frozen tolerance, resume a failed scoring run, or silently swap scoring paths based on CPU alone.

## Precision sensitivity: same histories, separately recurrent actors

Identical 142B EMA weights, independent zero initial state per game and variant. Advance each on the **same** D0 observation/mask sequence, no resampled actions fed back. Compare every legal button and its own aim block via common FP64 Fourier expansion and normalization, TV = half L1 on `p(button) p(aim | button)`. Hold is separate. These are probability distances, not counts of sampled disagreements. Summary weights decisions equally.

| From → to | Mean joint TV | p95 | Max | Button argmax flips | Joint argmax flips |
|---|---:|---:|---:|---:|---:|
| Fast CPU FP32 → Torch reference | 0.00000047 | 0.00000332 | 0.0000434 | 0 | 0 |
| Native C → Fast CPU FP32 | 0.00000187 | 0.00000600 | 0.0000409 | 0 | 0 |
| Native C → rollout proxy | 0.01576 | 0.04795 | 0.41489 | 14 | 280 |
| Native C → trainer proxy | 0.01593 | 0.04827 | 0.44898 | 13 | 286 |
| Rollout proxy → trainer proxy | 0.00229 | 0.00739 | 0.09328 | 1 | 46 |

The per-step batch here shrinks from 14 lanes as games finish; this is **not** the fixed-state comparison above. Native-to-rollout mean button TV 0.00207; hold TV max <8e−18. No basis to attribute tap collapse to these arithmetic differences. The mean rollout-to-trainer joint KL of 5.79e−5 nats is not an estimate of actual PPO minibatch KL (different state initialization, packing, histories and kernels).

- The [FP32 precision flags](../response/run.py#L43) govern wide GEMMs, **not** the BF16 [set MLP](../../bopl_rollout_v4.cu#L309). Both proxies use `PolicyV4.set_dtype=torch.bfloat16` to round row operands, embeddings, and hidden outputs, with FP32 accumulation and pooling. The [trainer](../../bopl_v4.cu#L1731) rounds projected KV too; the [batched rollout](../../bopl_rollout_v4.cu#L469) uses BF16 KV weights without storing BF16 projected KV. To isolate rounding, keep the reference operation order in both; the rollout proxy does not reproduce reassociated attention, kernel reductions, grouped GEMMs or GPU arithmetic. This is not the eval `use_bf16=True` option and does not establish the historical 142B training settings.
- Reuse [actor_drift](../actor_drift/README.md)'s pinned 14 development rounds (16,543 active ticks; 96 restricted decisions). The old session was inferred D9; here Linux q32, FORM_BODY=0, D0 sidecar, repeat 4, recorded two-seat packets and assumed tap history. Replay asserts hashes, forced actions with no corrections, natural end and winners. Blank privileged `[4764:4812]`, not geometry. Matching endpoints do not prove intermediate Mac equality. X01 native C vs Linux forced shim on every row: max button/hold delta 0.000214; combo-zero aim max 0.001152. The shim exposes only combo-zero aim while forcing, so the all-combo comparison uses native C raw output as a deployment proxy, not direct Mac logits.
- This differs from checkpoint swaps, [RNG-only tests](../sampler_gap/README.md), and [shim cross-platform checks](../mac_native/README.md). These selected, correlated development histories say nothing by themselves about wins, significance, human strength or generalization.

## Reproduce (repository root)

Local archives and pinned native libraries listed in the report required for the probe, not the synthetic tests. No writes by the probe except stdout. Local reference run took ~45 seconds on one pinned CPU; floating-point differences across builds are expected.

```bash
set -o pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
py=native/artifacts/rl/venv/bin/python
nice -n 19 taskset -c 10 "$py" -B -m unittest train.research.history_gap.test_probe
nice -n 19 taskset -c 10 "$py" -B -m train.research.history_gap.probe | diff -u train/research/history_gap/report.json -
```
