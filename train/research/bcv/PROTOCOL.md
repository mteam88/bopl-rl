# BCV01 · frozen offline rejection screen (before fitting)

**Question.** Can a conditional-button prediction reduce policy-gradient variance enough to justify a trainer prototype? No intervention in the simulator, no deck/menu teacher, no outcome prediction at play time. A pass does not establish a better policy or warrant a production change. A failure ends this particular learner proposal. No refitting or feature/threshold selection on the evaluation data.

## Fixed data and estimator

Use only the two archived, SHA-pinned `gradient_probe` 142B D0 self-play tapes. Fit on 48801, evaluate once on 48802. Both use legacy controls, four ticks, no banks, 49,152 joint decisions from reset per tape. Verify the original `learn_audit` arrays inside each tap against the pinned originals, actor/FFN reconstruction on complete evaluation games, action legality and reset boundaries. `reward_geometry.gae` uses post-action reward, γ=.995, λ=.9, initial ratio 1. Chunk each seat in chronological rows of 128; index 127 is only bootstrap. Keep these fixed chunks even across episode resets; GAE stops at terminal. Fit on all valid 48801 positions including a possible unfinished suffix. The earlier audits used both tapes: this is a development screen, not a pristine holdout.

Ridge regression on `[y/||y||, 1]` with summed squared raw-GAE errors + unit squared coefficient norm including intercept. Use one global scalar fit and 16 separate fits by observed chord (empty cells predict zero). Never infer unobserved action labels. No cross-tape updates. In the actor's exact masked button → conditional Fourier aim × independent hold distribution, let `S` denote the sample's joint log-probability gradient in the 165 raw logits, `p` the 16 button probabilities, and `b` the sampled chord. For each valid position:

* Raw policy contribution `A S` (no entropy, critic or belief gradients).
* State-only adds `−q_state S`.
* Button adds `−q_b S + [0_144, p ⊙ (q − p·q), 0_5]`.

This extra term has zero conditional expectation at fixed on-policy probabilities with detached predictions because the conditional aim and hold scores integrate to zero. This is **not** an identity after arbitrary replay weights, clipping, shared optimizer transforms or adaptive refits. Fixture tests integrate a small masked joint distribution and check analytic derivatives against autograd. Use recorded raw logits, FP64 arithmetic for score, regression and aggregation, FP32 parent FFN reconstruction as in `gradient_probe`. Multiply by `y` for actor matrix gradients or by the fixed actor transpose and post-ReLU FFN features for `ffn_out`. No backward pass through recurrence.

## Decision rule

One unit is a whole **completed game** on 48802. Combine both seats; sum contributions over valid decisions, no per-game length normalization. Drop the unfinished suffix for this estimand only and report the amount excluded. For each estimator report trace of sample covariance across the summed game vectors, centered within estimator, denominator games−1. Use common game resampling multiplicities (10,000 multinomial bootstrap replicates, NumPy default_rng 624111); report button/raw and button/state trace ratios and equal-tailed 95% percentile intervals for each. This is a conditional precision heuristic, not a formal test over independent trainers or over different stationary policies: one evaluation stream, possible position/length dependence, sparse endings, small number of games and no correction for prior discovery.

**Advance only if** actor button/raw ≤ .85, actor button/state < 1, both actor upper bounds < 1, FFN button/raw ≤ 1, and replay button/raw < 1. FFN vs state and replay vs state are descriptive. All gates required; degeneracy, nonfinite outputs or failed integrity checks mean no advance. No additional seed or optional stopping.

**Replay sensitivity.** Use all 768 evaluation seat rows, including suffix; split once into four unpaired 192-row pools via `replay_mass.pools` seed 2112. In each pool make 64 independent first-draw batches of 96 rows with replacement using a single advancing RNG seed 2113 and `p_i ∝ (sum |A_i|)^.8 + 1e-6`. Preserve native `.2` importance power and mean/sample-SD normalization over all 96×128 slots, including the bootstrap zero, for raw policy. Apply **only the additive correction** at full inverse `1/(192 p_i)` on valid slots, divided by a single frozen fit-tape scale (population SD of raw A including zeros, each fit row weighted by the same priority formula normalized across all 768 fit rows). All terms divided by 96×128, initial ratio 1. Compare the equally weighted **mean of the four within-pool sample covariance traces** of actor gradients over matched draws. Record maximum inverse weight; no clipping. Redraws measure replay noise conditional on these rows; they are not new games. No stale-policy or native CUDA claim.

## Reproduction and limits

Root of checkout; no BOPL overrides. Use the local RL Python environment. Reject if CPU affinity, niceness, single-thread environment, source pin or input hashes differ. `--pin` hashes source only, not tapes. Before the real run obtain independent review and supply that reviewed digest literally; never substitute a newly computed hash automatically. Use fresh exclusive output; incomplete output is not a result. CPU 8, nice 19, one thread, no GPU, no simulator, at least 16 GiB available, 1,200 s CPU and wall limits. PAUSE sentinels in repo root, research root, study source, artifact root or direct artifact subdirectories abort at checkpoints. `usage` reports user CPU seconds, system CPU seconds and Linux peak RSS KiB.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
P=native/artifacts/rl/venv/bin/python
nice -n19 taskset -c 8 "$P" -B -m unittest train.research.bcv.test_check -v
nice -n19 taskset -c 8 "$P" -B -m train.research.bcv.check --pin
# Only after review, with REVIEWED_SHA256 set to the approved literal:
(set -C; timeout -k 5s 1200s nice -n19 taskset -c 8 "$P" -B -m train.research.bcv.check --run "${REVIEWED_SHA256:?}" > train/research/bcv/result.json)
```
