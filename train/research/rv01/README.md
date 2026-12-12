# RV01 · Can the first eight decisions change a winner?

[Protocol](PROTOCOL.md) · [Frozen dependencies](pin.json) · [Source sampling](play.py) · [Forked trajectories](screen.c) · [Estimator](score.py) · [Independent point-estimate audit](verify.py)

**Do not advance the recently-decisive selector.** Giving it eight auxiliary starts per 56-lane barrier bought less than one extra opposite-winner contrast per 100 starts over a tight age-and-kit match, and on the scratch policy it lost to simply taking the oldest starts. This rules out promotion by the preregistered decision rule, not the possibility that other curricula help.

| Result | [Scratch D0, 24.576M](legacy.json) | [142B EMA + D0 learner 12.288M](base.json) |
| --- | ---: | ---: |
| Roots / games represented / fresh forks | 2,688 / 390 / 10,752 | 1,792 / 305 / 7,168 |
| Positive roots / mean priority dose of 8 | 132 / 2.75 | 122 / 3.81 |
| Flip: priority / matched | 4.68% / 3.93% | 1.49% / 1.35% |
| Priority − matched, pp (95% lane bootstrap) | +0.747 (+0.078 to +1.015) | +0.147 (−0.294 to +0.541) |
| Fixed-selector sensitivity, 95%, pp | +0.171 to +1.407 | −0.355 to +0.673 |
| By pool, pp | +0.756, +0.503, +0.981 | +0.294, 0 |
| Mass differing from match | 10.20% | 19.60% |
| Flip: clock / uniform | 6.45% / 1.00% | 1.17% / 0.47% |
| Both decisive: priority / matched | 24.56% / 21.36% | 34.57% / 27.40% |
| Flip given both decisive: priority / matched | 19.06% / 18.42% | 4.32% / 4.92% |
| Contrast from more endings + conditional component, pp | +0.600 + 0.147 | +0.331 − 0.184 |
| Priority − matched for flips before SD, pp | +0.040 | +0.183 |

The primary policy is immature; the second was not trained from scratch at D0. Do not average the panels. In the first panel 34/132 positive and 25/2,556 negative roots had any flip; the second had just 7/122 and 11/1,670. Of all 108 and 34 flipped edges respectively, only 9 (6 roots) and 22 (12 roots) ended both ways before sudden death. **No clock-selected flip ended both ways before sudden death.** This is not evidence for training a clock-biased policy either. On the continuation, the modest positive overall effect came with a *lower* conditional flip rate. The much larger contrast against unstratified uniform is misleading about the incremental value of seeing the source outcome. Sparse cells force agreement, and the percentile intervals are approximate, particularly with duplicate lanes in the resamples. Neither panel estimates variation across training runs.

All 280 clone audits and eight tests passed. No timeouts recorded on fresh branches. Measured source suffixes and branches logged 11,950 and 37,106 encoder overflow counts, without exclusions. The two panels used 1,227,727 source and 2,161,610 fork joint decisions in 1,655.6 CPU seconds total. The scalar audit reproduced both panels and the classifier returned `Advance: False`.

**Scope.** This is a stricter development screen than RV00, not a direct learning experiment. It changes policies, starts, matching, tape perturbation duration and negative sampling together, so differences from RV00 cannot be attributed to one of those factors. Policies play themselves on their training maps. These are not live or held-out human games. The pre-SD split is based on both continuations ending before tick 6960, not just on the root time.

**How to read it.** Reweight exactly eight selected slots per barrier; uniform fills when fewer than eight positives qualify. The comparison is a hypothetical *allocation of starts*, not a reward or a suggested runtime policy. A large total variation distance means more mass actually moves between priority and matched. Flip uses all four one-seat contrasts per root including non-endings in the denominator; conditional flips count only edges with two decisive outcomes and are descriptive, not a causal effect. Changing the first eight decisions' random numbers can change the opponent's responses, downstream action distributions and simulator RNG consumption even after recoupling. It can find mistakes and self-loss, not necessarily policies that learn from them.

## Reproduction

Run from the repository root. Raw rows are ignored by git. Each JSONL record includes the pre-source metadata (`age` and `total` in decisions), `source` and four `fresh` outcomes in A0B0, A0B1, A1B0, A1B1 order. Each outcome is `[decisions, winner (+1 A / −1 B / 0 none), ended, timeout, final_tick, encoder_overflow_count]`. Private binding built in ignored scratch. No CUDA. One thread. Assertions required. Tests include a synthetic complete panel. The scalar checker added after freezing verifies the original pin, source/reset continuity, all four allocations and outcomes; it also recomputes the frozen lane bootstrap using the original estimator.

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
D=train/research/rv01
P=native/artifacts/rl/venv/bin/python
taskset -c 8 nice -n15 "$P" -B -m unittest discover -s "$D" -v
taskset -c 8 nice -n15 "$P" -B "$D/verify.py"   # closed panels only; optional argument legacy or base
"$D/run.sh" --smoke
# Measurement uses exclusive writes. In a clean copy on the same host, with
# original pin.json but neither panel's JSON or JSONL present:
"$D/run.sh" --pin ec6fe231791da0c095d5a480edd64652b389c6b74cdb36f52f1fdd4ed5ca7834
```

To freeze a *different* build in a new output directory, `run.sh --freeze` will produce a different manifest if code, compiler output or inputs drift. Do not silently treat those as the pinned run. The post-freeze verifier requires the original manifest.
