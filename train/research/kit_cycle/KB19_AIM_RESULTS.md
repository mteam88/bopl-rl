# KB19 · The actor aims differently when it requests Beam

**The actor changed direction in 379 of 382 edits.** The average absolute change was 53.27 ± 3.19 circular bins, or 75.21° ± 4.51°, including the three unchanged draws. All pairs were directional. No pairs went to neutral, left neutral or stayed neutral. Both rivals, both seats and all six orders showed changes.

[KB18](KB18_RESULTS.md) added Beam while preserving an aim sampled for no ability. That intervention failed, with a terminal change of −0.49 ± 0.66 points. The [native actor](../../../eval/gpu_eval.py#L311-L333) selects a different aim distribution for each button code. The [simulator](../../../native/src/rollout/mod.rs#L13793-L13807) uses the submitted direction on entry, including a separate transformation on the ground. A 75° difference in the input does not imply a 75° difference in the resulting action.

**Decision** — Proceed to preparation of the [fresh three-arm test](KB19.md). Keep the actor unchanged. This replay used only KB18 base prefixes. No edited packet entered play, no outcomes were scored and there is no evidence here of a score improvement. On these starts, at most 379/2,976 or 12.74 percentage points of score could be gained by changing aim alone compared with adding Beam at the original aim. This ceiling assumes every changed packet turns a loss into a win and identical packets give identical continuations. It does not bound a fresh panel or the comparison with native play.

[Design](KB19_DESIGN.md) · [Replay](kb19_aim.py) · [All counts and estimates](kb19_aim.json) · [Supplement](kb19_coupling.json)

## Results

The KS07 mixed actor had 486 eligible windows on 2,976 starts. It naturally requested Beam on 104. The remaining 382 entered this comparison on 91 maps. Each pair shares the same observation, incoming memory, jump, hold and random numbers. Only the button code used to select aim changed. The rival packet came from the original recording.

TV is total variation between the two conditional aim distributions in percent. Changes and TV per assigned start count zero outside the 382 edits. Uncertainty is ±1.96 paired standard errors over 124 maps using ratio residuals including empty maps. Seats and orders share maps. Widths describe variation across maps conditional on the policies and sampling schedule. A zero width for a sample with every draw changed does not establish certainty on new data.

| Group | Eligible / assigned | Changed / edits | Changed % of edits | Changed % of assigned | TV % of edits | TV % of assigned | Mean distance in bins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled | 486 / 2,976 | 379 / 382 | 99.21 ± 0.89 | 12.74 ± 2.44 | 99.33 ± 0.46 | 12.75 ± 2.43 | 53.27 ± 3.19 |
| DC01 broad 12881 | 292 / 1,488 | 235 / 238 | 98.74 ± 1.42 | 15.79 ± 3.36 | 99.22 ± 0.64 | 15.87 ± 3.35 | 51.95 ± 3.87 |
| R2 | 194 / 1,488 | 144 / 144 | 100.00 ± 0.00 | 9.68 ± 2.77 | 99.52 ± 0.65 | 9.63 ± 2.76 | 55.47 ± 4.70 |
| Seat 0 | 247 / 1,488 | 206 / 207 | 99.52 ± 0.94 | 13.84 ± 3.33 | 99.40 ± 0.64 | 13.83 ± 3.32 | 56.79 ± 4.60 |
| Seat 1 | 239 / 1,488 | 173 / 175 | 98.86 ± 1.60 | 11.63 ± 2.79 | 99.25 ± 0.71 | 11.67 ± 2.78 | 49.12 ± 4.56 |
| Order 0 | 76 / 496 | 63 / 64 | 98.44 ± 3.06 | 12.70 ± 3.05 | 99.21 ± 1.04 | 12.80 ± 3.03 | 59.34 ± 9.81 |
| Order 1 | 99 / 496 | 72 / 72 | 100.00 ± 0.00 | 14.52 ± 3.42 | 99.24 ± 1.38 | 14.41 ± 3.41 | 45.35 ± 6.62 |
| Order 2 | 54 / 496 | 40 / 40 | 100.00 ± 0.00 | 8.06 ± 2.60 | 99.999 ± 0.002 | 8.06 ± 2.60 | 66.35 ± 11.80 |
| Order 3 | 57 / 496 | 41 / 41 | 100.00 ± 0.00 | 8.27 ± 2.67 | 99.998 ± 0.004 | 8.27 ± 2.67 | 70.20 ± 9.84 |
| Order 4 | 118 / 496 | 99 / 100 | 99.00 ± 1.97 | 19.96 ± 4.20 | 99.94 ± 0.08 | 20.15 ± 4.19 | 46.96 ± 5.40 |
| Order 5 | 82 / 496 | 64 / 65 | 98.46 ± 2.93 | 12.90 ± 3.44 | 97.77 ± 1.91 | 12.81 ± 3.41 | 47.08 ± 7.29 |

Orders 0–5 follow the permutations of Roll, Beam and Platform in that sequence. Code zero is neutral. The 255 directional codes wrap, so 1 and 255 are one bin apart.

## How much depended on the particular random draw?

The [installed PyTorch source](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Distributions.cpp#L588-L630) selects the largest probability divided by an exponential random value for a single draw. Reusing the generator gives the same noise to both distributions. Their TV is the smallest possible disagreement probability over all ways of sharing randomness. This particular sampler can disagree more often.

As a supplemental check outside the original decision, [reconstructing this noise](kb19_coupling.py) matched all 764 actual draws. [Lorberbom et al., Proposition 1](https://arxiv.org/pdf/2111.06888#page=15) gives the chance of choosing the same code under ideal continuous shared noise. Integrating over that noise with the recorded distributions fixed gave **99.44 ± 0.39%** expected changes. Observed minus expected was −0.23 ± 0.79 points. An independent calculation using sorted probability ratios agreed within 10⁻¹² points. This checks sensitivity to aim randomness only. As with the [Faynt release](https://x.com/coatol5/status/2110093868658205184) and [evaluation](https://arxiv.org/abs/2610.02144), a policy's actions and competitive results require separate measurements. No external performance numbers enter this study.

## Verification

The CPU 5 replay ran 13:15:52–13:18:30 ET on Dec 15. Each batch has its own digest and receipt. Reconstructed the 150 decisions from reset, matching all 417,452 live pilot packets, both packed button masks and full prefix telemetry. Verified initial memory and each recurrent transition with a second forward implementation. No archived hidden states were assumed. At query times a second native call on a cloned generator changed only the button return. Direct decoding matched both native aim logits, masks, draws and final generator states at full batch shape. Only natural packets and memory continued.

Six synthetic tests passed. Independent reconstruction matched 107,136 assignment bytes, all eligibility decisions, 382 pre-aim states, 764 draws, 110 counts and 55 estimates and widths within 3 × 10⁻¹⁴. A separate native DC order 1 replay matched 34,980 live pilot packets, 59 eligible openings, 17 natural Beam requests, all 42 edits, pre-aim state digests and 21,504 probabilities. Independent reviews checked the trigger, sampling, map residuals and supplemental formula.

In the KB18 guarded environment run `kb19_aim.py replay /tmp/FRESH/replay`, hash complete.json externally as H, then `kb19_aim.py score /tmp/FRESH/replay H`. Save the JSON as a report and hash it as R. For the supplementary check use `kb19_coupling.py /tmp/FRESH/replay H REPORT_PATH R`.

- Replay `/tmp/kb19-replay.FXIw4BTD/replay` H `6b0ef0579c27476c83a92d56e0d5f8fb993cdd554db32e95dd21d874e782f599`
- Report R `4fabc0442cc8ac59e1ae45e6e402e9eb3ec2ac6878231d4b3e77dbbc988fc413`
- Supplement `c41fbe55ba08a046954cb3679ba979aae47bf9508f257356993965cc22060d49`
- Independent recount script `9fe5b477c441fa7d77579e3fb5f5def066ac332201de8a1c43d8f3ba76597bcf`
- Independent native output `5d333e225b7eb370d6b21ee7f4051140d1c80e01834a6b91c96a810443882885`
