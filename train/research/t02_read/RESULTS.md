# T02 · the ranked veto replicated; the gate alone is not enough evidence

**All frozen gates passed on T02 alone.** The privileged 24-tick controller gained **2.09 score points per 100 games vs raw** (95% paired map interval +0.45 to +3.70), and **1.86 vs the same gate with uniform alternatives** (+0.81 to +2.90). The raw comparison was smaller than T01, particularly on stress. This is fresh scenario evidence on familiar maps and related rivals, not new players or training seeds. Neither the hidden world fork nor its future random stream is a permissible live input.

## Frozen tests

[T02 plan](../tactical_replica/PLAN.md) and [T01 analysis](../tactical/PLAN.md): 142B EMA, q32, D0 both seats, repeat four. R kept each sampled action; T and U switched only when raw lost the neutral-rival forecast and some alternative did not. T ranked three alternatives, U sampled uniformly including predicted losers. They shared a random tie order. Opponents reacted in the actual games. Each trial had 1,984 matched trios (5,952 games). T02 included all 124 maps, four new deals per track per map, both seats. No pooling or exclusions.

| T02 arm | W / L / D | Score | Timeout | Sudden death | Mean ticks | Games with overflow |
|---|---:|---:|---:|---:|---:|---:|
| R | 907 / 994 / 83 | 47.81% | 45 | 715 | 4,008 | 27 |
| T | 943 / 947 / 94 | 49.90% | 50 | 778 | 4,208 | 29 |
| U | 911 / 989 / 84 | 48.03% | 47 | 751 | 4,113 | 29 |

| Score difference (pp) | [T01](../tactical_audit/RESULTS.md) | T02 [95%] | T02 generalist / stress | T02 seat 1 / 2 |
|---|---:|---:|---:|---:|
| T − R | +4.31 | +2.09 [+0.45, +3.70] | +3.02 / +1.16 | +1.21 / +2.97 |
| T − U | +2.44 | +1.86 [+0.81, +2.90] | +1.51 / +2.22 | +1.61 / +2.12 |
| U − R | +1.86 | +0.23 [−1.51, +1.94] | +1.51 / −1.06 | −0.40 / +0.86 |

Test order: pooled T−R, then T−U. The other intervals are descriptive. Both T−R track estimates were positive; the stress interval crossed zero. T added 199 ticks on average and +3.18 pp sudden death, but T−R stayed +1.99 pp rescoring sudden death or ≥6,960 ticks as draws (identical indicators in every game); timeout increase +0.25 pp met the ≤1 pp cap. T changed 2,256/2,087,672 decisions (0.108%; 783 changes with all alternative forecasts tied). The [full report](report.json) includes all 2,107,592 T branches, aggregate fork ticks, writer overflow and timing. Candidate-only T p99 was 836 µs, 1,599 µs on predicted raw losses; 17 decisions ≥16,667 µs. Not Mac or end-to-end timings.

## What to test next (post hoc; not gates)

**The forecast is not ground truth.** At the first eligible root, before histories differed, *all* 846 T02 raw forecasts predicted a loss. With both actors continuing normally, just **205/846** R games actually lost within 24 ticks. T lost 71, U lost 146 within that window (T01: R 194, T 42, U 137 of 835). Paired within those T02 roots, T averted 164 short-window losses and introduced 30 (T01: 173 and 21); averting a loss here can mean simply postponing it. The prediction assumed neutral opposition and release after the current hold; actual R differs on both sides. T and U could switch again *inside* that window (186 and 208 games), so this is the effect of the composed policies, not a single action. Count actual induced losses alongside rescues and use reacting continuations, not neutral forecasts alone, to judge a replacement.

**Do not assume one switch suffices.** T intervened more than once in 469/846 changed games. Even where T and U chose the same first alternative (598 games), later choices contributed 13.5 of the total 37 net T−U points. For the hypothetical first-only controller, scores are known for games with zero or one override. Allow every other game any score in [0,1]: the resulting T02 score lift bounds are −6.43 to +17.21 pp vs R, −5.75 to +6.70 pp vs uniform-first (a shared first choice implies identical first-only paths). These are finite-panel bounds, not confidence intervals. Don't condition a causal claim on post-switch counts.

**Cheap development diagnostic:** if testing a privileged first-only controller, restrict to the [80 T01 training maps](../risk_pilot/PLAN.md), not T02. Keep all 1,280 trios. Under exact deterministic reproduction with the *original tapes*, just **298** ranked counterfactual paths are missing, **381** distinct missing paths including uniform-first. No change or one change needs no new outcome; if the first packets agree, the two first-only paths are identical. This shortcut requires a separate frozen design with reproduction checks on common prefixes, controls and drift, not a new look at RP01 or an assumed free pass to reuse unmatched games. An imprecise null won't rule out repeated intervention. A deployable proposal needs new paired tests against raw and same-trigger uniform on its own histories, including ordinary negatives.

## Independent reconstruction

[Audit](audit.py) checks the two receipt seals, input and ledger SHA-256s, recorded tactical source/binary hashes, X01-derived deal generation and block rejection, policy/world IDs, seat and kit order, endpoints, per-decision permutation choices, observable prefix and no-divergence invariants, timing counts and every published number in both scorer reports. Sum paired integer half-points by map, index directly with 20,000 PCG64 whole-map resamples (T02 seed 82570999), linear percentiles. Both reports matched exactly. The original verifier covers the private build and deeper provenance; the ledger cannot recover per-step traces, raw timings or prove independent custody. No game replay, runner or scorer import in this audit.

T02 inputs `c530d796575357a91888eb0c313dd8461b86d483045c67f29c03d91134f12c66`; games `6d80a8a82ed9dff35f861192c6c787d193fd34e1a2342678cc6a9f8ff4ad74cb`; receipt `0e931109c238e352b0e1e5ee08e2f73f8865885398f99b45de50446c7d31cfad`.

```sh
# From root, with the closed T02 verifier stdout in "$VERIFIED".
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
cpu() { taskset -c 6 nice -n19 native/artifacts/rl/venv/bin/python -B "$@"; }
cpu -m unittest train.research.t02_read.test_audit -v
cpu train/research/t02_read/audit.py "$VERIFIED" | cmp - train/research/t02_read/report.json
```
