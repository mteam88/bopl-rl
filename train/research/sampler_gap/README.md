# Fixed-logit stochastic sampler check (CPU only)

No trials, checkpoints, model inputs, or compiled CUDA. From repo root:

```sh
CUDA_VISIBLE_DEVICES='' nice -n19 taskset -c 8 /usr/bin/python3 -B -m train.research.sampler_gap.probe
CUDA_VISIBLE_DEVICES='' nice -n19 taskset -c 8 /usr/bin/python3 -B -m unittest train.research.sampler_gap.test_probe -v
```

**Question.** Given identical finite FP32 game logits and a valid mask at temperature 1, could sampling alone change inference materially? `probe.py` integrates the selection law by binary searching the full uniform grids, not by comparing unrelated random streams. Strict comparison plus minimum winning index means an action gets only the increase over the *running maximum* CDF; remaining mass goes to the last legal index. This works even for non-monotone lane boundaries. TV is half the L1 distance between laws, i.e. the minimum possible mismatch probability over couplings and a bound on any action-event probability change.

**Source contracts** (reviewed at c326a1ff):

- `train/pufferlib-bopl.patch:2529–2648`: 32 contiguous chunks, FP32 XOR sum and inclusive scan, subtract local mass then walk. Model uint32 uniform as `float32((float32(i)+0.5)/2^32)`; model expf/logf as host double then FP32. `max dLSE` isolates changing to the strided reduction at lines 3194–3216, **not** CUDA intrinsic error, logprob storage, joint summation, or a PPO ratio bound.
- `train/bopl_agent.c:447–457`: FP32 subtraction, double exp/accumulation and 53-bit uniform, skips illegal actions. Reference is max-shifted double softmax over legal logits (like `train/research/actor_drift/probe.py:33–46`, but using the same game logits). `eval/gpu_eval.py:336–345` uses torch.multinomial on masked softmax, **not** the trainer warp; its implementation is not simulated.
- `train/bopl_puffer.h:1362–1394`: all 256 aim bins legal; standard and single-slot button masks and 5-way hold tested. A forced singleton holds exactly under these ordinary logit scales. No BF16 encoder, recurrent-state, Fourier decoder implementation differences, or game feedback included. Hardware rates are unmeasured; no installed cuRAND version or device math assumed bit-exact.

**Synthetic results.** 128 rows per head/mask per scale (1, 6, 20 standard deviations on Gaussian logits, or on K=4 Fourier coefficients + neutral for aim). Across these 1,536 rows the largest train/live TV was 3.13e-6 aim, 1.88e-6 buttons, 1.87e-6 hold. Largest live/reference TV was 1.87e-8. Largest lane-grouping dLSE was 3.81e-6. Not population estimates. For autoregressive aim, add button TV, worst conditional aim TV and hold TV; if every visited state had errors no larger than those synthetic maxima, a 300-decision one-player trajectory would differ under maximal coupling with probability at most 0.00207. This is conditional, **not** a bound from observed play. A sampler-only explanation for a large win-rate gap looks weak; check same-history logit drift first. No bound on the cumulative effects on learning follows.

**Two real design hazards despite small TV:**

1. With `[0,-50,-50,-50,-50]` the reference assigns ~1.93e-22 to the last choice, native assigns zero, but the modeled trainer assigns 128/2^32 (~3e-8). Uniform `1` fails `<` even at exact CDF 1 and triggers last-legal fallback. That is ~30 events per billion such draws, not usable sustained exploration. A common shift can also spoil normalization: `[0,0,0,-50,-50] + 1e6` gives TV 0.026, an intentional stress case, **not** evidence of real offsets.
2. A masked lane can win through different prefix groupings. Single-slot mask, `[0,0,-2,-2,0,-1] + [0]*10`: CDF rises from 0.6452988386154175 at 5 to 0.645298957824707 at illegal 6 despite zero mass; `512/2^32` goes there. Mean illegal mass across single-slot fixtures was 3.54e-8, 2.17e-8, 3.61e-9 at the three scales respectively. Actual CUDA witnesses may differ. The environment range-checks but does not re-mask free buttons (`bopl_puffer.h:1991–1999`); PPO can store an impossible action logprob near -10000 and write a gradient for that column (`pufferlib-bopl.patch:3172–3182,3263–3272`). Native cannot choose a masked action. Correctness issue, not evidence of a major strength effect.

**Next change to test separately:** require legality in the candidate predicate, sample max-shifted unnormalized weights against an aligned total (avoid adding then subtracting a large common offset), handle the uniform endpoint, and use a high-mass legal fallback. Check masked winners and fallback counters on device with synthetic rows before touching a real training run. Do not infer bitwise CUDA parity from the CPU port.
