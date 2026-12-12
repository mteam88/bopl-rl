# Temporal prior: falsifying the flat-logit match · 2026-12-12

**The tail prior delivers long runs. The iid placebo does not isolate timing.** Even on identical historical states the tail has higher repeat probability and lower conditional button entropy. A single iid mixing weight cannot match both. Treat this as a potential *combined* exploration intervention, not evidence of better play. No training, search, win estimates, current experimental artifacts or live play.

## Hypothesis and negative controls

Use the [historical direct](../../../docs/RENEWABLE_HOLDS.md) policies after 24,576,000 learner decisions. Zero artificial delay, two sampled copies, training Rust sim with form export on, decision every four ticks. Eight legal button logits: none or one slot, with or without jump. After a nonempty slot, add `log(3q/(1−q))` to both logits for repeating it. Tail: `q=1/12` after one decision on that slot, `q=3/4` after two or more. Placebo: independent high tag with probability 1/4 per seat per decision; otherwise low. Raw: no offset. Episode start and after idle are always unchanged. Full offsets throughout, no taper. Jump changes never reset slot age. Aim conditioned on the sampled buttons, no action rewriting. The critic is used only to check historical replay identity.

For flat logits, repeat probability after offset is exactly `q`. Ignoring boundaries, all three mean run lengths are `4/3`. Tail reaches nine decisions with probability `(1/12)(3/4)^7 = 1.1124%`, vs `(1/4)^8 = 0.001526%` for placebo and raw. In this null the tail high share among eligible decisions is 1/4, matching placebo's *conditional* entropy (given the tag). Real repeat probability `p` instead maps to `rp/(1−p+rp)` with `r=3/11` or `9`. Age is endogenous, not a random tag.

## Identical historical rows

[Audit](../learn_audit/sample.py) caches have no logits. Regenerated the first 8,192 joint decisions from each CPU self-play stream (48801/48802); checkpoint SHA, seed, both pre-action values, ticks and both done flags matched exactly throughout. These are **not** logged learner or PPO rows. Computed one-step probabilities on these same raw trajectories, **not** counterfactual future trajectories. Eligible means the previous decision had a nonempty slot. Placebo averages the two conditional moments analytically, not the entropy of the marginal mixture.

| Seed | Eligible / seat decisions | Raw repeat p10 / median / p90 | Tail repeat first / later | Tail vs placebo repeat | Conditional button entropy, nats (tail vs placebo) |
|---|---:|---:|---:|---:|---:|
| 12401 | 9,253 / 16,384 | .113 / .272 / .431 | .096 / .763 | .2793 vs .2578 | 1.603 vs 1.632 |
| 12402 | 9,744 / 16,384 | .111 / .300 / .493 | .103 / .808 | .3171 vs .2741 | 1.487 vs 1.548 |

An iid high fraction matching a moment on these rows must be `(tail−low)/(high−low)`. For 12401 it would be **28.4%** for repeat, **32.8%** for entropy and **22.6%** for the scalar repeat-offset Fisher `E[p(1−p)]` (not the full network Fisher). For 12402: **31.8%, 42.3%, 10.8%**. Matching the high fraction alone also fails: the same high offset acts differently on rows already in long runs. E.g., 12402 raw mean repeat is .277 after one and .364 after two or more. This is a deterministic incompatibility on these row sets, not a significance claim about unseen checkpoints.

## Closed-loop check

16 fresh matched fixtures per checkpoint, each to terminal or 256 joint decisions. Shared starting map, lineup, world seed and per-step Gumbels across arms; separate placebo tags. The two seats are **not** independent replicates. Starts count entries into a nonempty slot from another slot or idle, even if the ability cannot activate. Reaching nine means nine sampled consecutive decisions, not necessarily 36 completed ticks, a charged ability or any detected use. Mean observed length includes boundary-truncated runs. Last column is actual summed activation telemetry for all three slots per 1,000 seat decisions.

| Seed | Arm | Seat decisions | Reached ≥9 / starts | Mean length | Runs ending at window boundary | High / eligible | Activations / 1k |
|---|---|---:|---:|---:|---:|---:|---:|
| 12401 | raw | 6,112 | 0 / 2,211 | 1.336 | 19 | — | 32.07 |
| | tail | 5,842 | 25 / 2,077 | 1.390 | 19 | 806 / 2,868 | 31.67 |
| | placebo | 6,844 | 0 / 2,637 | 1.336 | 18 | 843 / 3,504 | 34.48 |
| 12402 | raw | 6,554 | 0 / 2,580 | 1.411 | 22 | — | 45.62 |
| | tail | 6,828 | 47 / 2,727 | 1.437 | 18 | 1,184 / 3,900 | 45.25 |
| | placebo | 6,768 | 0 / 2,722 | 1.353 | 18 | 896 / 3,665 | 46.99 |

Long runs appeared in 14/16 and 13/16 tail fixtures. Zero observed in a small control sample does not mean impossible: the **historical** 12402 prefix had 7/6,791. [Paired resampling](paired.py) of these new 16 fixture indices per checkpoint (10,000 bootstrap draws; ratios recomputed on pooled counts) gives descriptive 95% ranges for tail minus placebo mean conditional repeat **+3.48 pp [1.11, 5.57]**, **+5.38 pp [1.92, 8.84]** and entropy **−.041 [−.068, −.018]**, **−.069 [−.106, −.031]**. These small-sample intervals do not cover training variation or adjust for multiple comparisons. Do not interpret bootstrap zeros as bounds on rare events. Unequal survivorship changes exposure, and opening windows are not whole games.

**Decision:** if testing this prior, keep an unmodified direct baseline; label the iid arm an offset-distribution control under the flat null only. Require benefit on held-out game outcomes after removing the prior. Log actual tag share, entropy, run lengths, activation and pre-cutoff outcomes. PPO must reuse the rollout tag and offset (including any schedule) when scoring sampled buttons. These observations do not predict adaptation under training.

## Reproduce from repository root

Requires existing CPU evaluator libraries, `renew_ab/direct_{12401,12402}` weights/sidecars, 12401 style and `learn_audit/fresh{48801,48802}.npz` under `native/artifacts/rl`. [Report](report.json) includes hashes, fixed-row aggregates and per-fixture counts. Two runs produced byte-identical JSON (SHA-256 `d7b35b25515fed125dec5125528737caa3ccf99ada73778eccb52144fd4381b1`; 28.37 and 29.09 CPU seconds).

```bash
set -o pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
D=train/research/repeat_prior
P=(nice -n15 taskset -c 10 native/artifacts/rl/venv/bin/python -B)
"${P[@]}" "$D/test_probe.py"
"${P[@]}" "$D/probe.py" | cmp - "$D/report.json"
"${P[@]}" "$D/paired.py"
```
