# KB13 · Current opposing slots moved Roll requests in the opposite direction

At decision 31, the mixed bot was **less likely** to request Roll against Grenade / Dash / Missile in the recorded openings. But substituting just those opposing ability fields, keeping memory and every other current input fixed, **raised** the request probability on average. This happened against both rivals and in both comparison policies. The current opposing slots alone do not explain the drop.

The [exploratory plan](KB13_HISTORY.md) used the same [closed KB13](KB13_RESULTS.md) games. Each pilot had 2,976 paired openings across 124 maps, two seats, six orders and two rivals. Both actors originally reacted at D0 repeat four. Here only archived actions entered the simulator. All changes below are counter minus random in percentage points, with ±1.96 paired map-clustered standard errors. They describe these policies and the included histories.

## When both Roll timers were ready

Mixed had 2,808 qualifying pairs at ticks 125–128. Its mean Roll probability fell from 4.15% to 1.67%. The two fixed comparisons use each side's original memory and remaining observation, with the sign always oriented toward the counter. The mean fixed change was +2.33 ± 1.14 points conditional on those pairs, or +2.20 ± 1.07 per 2,976 starts counting excluded pairs as zero. The larger mean absolute change shows that individual responses varied in direction. Draws count sampled requests in the original tapes.

| Pilot | Rival | Pairs / maps | Random / counter Roll draws | Natural gap | Fixed on random history | Fixed on counter history | Mean fixed change | Mean absolute change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | all | 2,808 / 124 | 122 / 46 | −2.48 ± 1.39 | +3.56 ± 1.94 | +1.10 ± 0.86 | +2.33 ± 1.14 | +5.48 ± 1.10 |
| mixed | dc | 1,379 / 124 | 63 / 22 | −2.72 ± 1.99 | +5.07 ± 2.71 | +0.57 ± 1.14 | +2.82 ± 1.58 | +6.30 ± 1.48 |
| mixed | r2 | 1,429 / 124 | 59 / 24 | −2.26 ± 1.71 | +2.10 ± 2.18 | +1.62 ± 0.90 | +1.86 ± 1.20 | +4.68 ± 1.27 |
| blend | all | 2,518 / 124 | 223 / 105 | −4.47 ± 2.22 | +7.26 ± 2.83 | +2.38 ± 1.34 | +4.82 ± 1.70 | +10.42 ± 1.58 |
| blend | dc | 1,218 / 122 | 108 / 52 | −4.00 ± 2.72 | +8.84 ± 3.47 | +2.06 ± 1.98 | +5.45 ± 2.25 | +10.52 ± 1.93 |
| blend | r2 | 1,300 / 124 | 115 / 53 | −4.91 ± 2.96 | +5.78 ± 4.03 | +2.69 ± 1.26 | +4.23 ± 2.15 | +10.32 ± 1.91 |
| ordinary | all | 2,457 / 124 | 226 / 138 | −3.64 ± 2.22 | +5.31 ± 2.40 | +2.46 ± 1.46 | +3.89 ± 1.54 | +10.01 ± 1.36 |
| ordinary | dc | 1,188 / 124 | 131 / 72 | −4.69 ± 2.85 | +4.18 ± 3.02 | +1.96 ± 2.23 | +3.07 ± 2.08 | +10.70 ± 1.71 |
| ordinary | r2 | 1,269 / 124 | 95 / 66 | −2.67 ± 2.67 | +6.37 ± 3.16 | +2.93 ± 1.48 | +4.65 ± 1.88 | +9.35 ± 1.60 |

Blend is the founder midpoint. Ordinary used matched RL. Each pilot selects its own histories. Against DC the mixed change on the counter history alone included zero, as did its change against R2 on the random history alone. The averaged estimate was positive against each rival.

* With no earlier rival activation on either tape, mixed had 2,078 pairs on all 124 maps and 91 vs 32 Roll draws. The natural gap was −2.69 ± 1.59 and the fixed change +2.17 ± 1.41. DC gave +2.36 ± 1.80 on 1,084 pairs and R2 +1.97 ± 1.57 on 994. Rivals could still move and request abilities.
* Among all 2,808 ready pairs, changing only the three opposing IDs gave +3.24 ± 1.26. This can create contradictions with the original timers and indicators. Including every ability request gave a natural gap of −2.53 ± 1.41 and a fixed change of +2.35 ± 1.15.
* Averaging incremental changes over all six substitution orders attributed +2.37 ± 1.09 to opposing ability fields, −2.20 ± 1.34 to other current inputs and −2.66 ± 1.18 to incoming memory. The terms sum to the natural gap before rounding. Memory encodes more than opposing abilities. The terms depend on grouping and can share interactions.

## Who remains in the comparison?

Mixed starts at 2,976 pairs each time. The first five filters accumulate. Readiness and absence of prior rival activations are separate subsets of valid pairs. Free means all 16 button codes were legal. A ready timer alone does not guarantee activation.

| Decision | Both live | Neither requested | Both free | Both own kits | Valid opposing rows | Both Roll timers ready | No prior rival activation | Ready and no prior rival activation |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2,976 | 2,976 | 2,976 | 2,976 | 2,976 | 0 | 2,976 | 0 |
| 30 | 2,961 | 2,855 | 2,855 | 2,855 | 2,855 | 0 | 2,119 | 0 |
| 31 | 2,961 | 2,825 | 2,825 | 2,825 | 2,825 | 2,808 | 2,078 | 2,078 |
| 45 | 2,952 | 2,099 | 2,099 | 2,099 | 2,099 | 2,082 | 1,086 | 1,086 |
| 59 | 2,841 | 800 | 800 | 800 | 800 | 800 | 322 | 322 |

The following table includes all valid mixed pairs, even before Roll is ready. Later rows select increasingly different histories. The larger negative memory term at decision 59 cannot establish a trend within the same openings.

| Decision | Pairs | Natural gap | Fixed change | ID only | Ability share | Other inputs share | Memory share |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2,976 | +0.38 ± 0.66 | +0.38 ± 0.66 | +0.04 ± 0.26 | +0.38 ± 0.66 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| 30 | 2,855 | −0.72 ± 0.50 | +0.75 ± 0.54 | +1.16 ± 0.78 | +0.92 ± 0.58 | −0.83 ± 0.74 | −0.80 ± 0.64 |
| 31 | 2,825 | −2.47 ± 1.38 | +2.32 ± 1.14 | +3.22 ± 1.25 | +2.35 ± 1.08 | −2.18 ± 1.33 | −2.64 ± 1.17 |
| 45 | 2,099 | −0.74 ± 0.85 | +2.34 ± 0.76 | +2.62 ± 0.90 | +3.44 ± 0.78 | +0.35 ± 0.82 | −4.54 ± 1.13 |
| 59 | 800 | −6.05 ± 2.57 | +1.44 ± 1.68 | +1.19 ± 1.60 | +2.48 ± 1.43 | −0.98 ± 1.55 | −7.55 ± 1.81 |

## Decision and receipts

Keep the actor unchanged. This measures request probabilities on sometimes inconsistent combinations of inputs. It does not establish what caused the waiting through tick 600, whether Roll would fire, or whether acting sooner would help. The original early score test failed at −0.50 ± 1.86 points. No promotion or human inference. Next distinguish memory of earlier opposing slots from memory of the rest of the opening by replaying those fields throughout the prefix.

Plan 4e318d16, implementation b247ed63. A development fixture caught swapped sample axes before release. All six synthetic tests passed. The CPU replay matched all 1,066,066 live pilot packets across the first 60 decisions of 72 tapes, the recorded telemetry and natural query logits and states. Reset contrasts matched the earlier reader. A separate recount matched the sampled bits, eligibility and 3,600 estimates with widths to within 4e−15 points. A second implementation reproduced all 4,620 probabilities exactly on 231 eligible mixed/DC order 0 pairs at decision 31, including 229 ready pairs.

- KB13 P `5714795d44c2d99f90f98ab8ac5aa20a6e4648cc9979b62cc45d6e922810fdff`
- KB13 C `aefdd5c2a7ebde0460fb3221167035d219b554c0efb136ef86a725a1aeb306e1`
- [Replay](kb13_history.py) SHA-256 `c3352d7bbb8178aac32c5914ff4e9d6660de6e024491f05bcaac2bec5c9314c9`
- Replay manifest H `ef9a21d19abdc250840d06fd8703058a952ce9310d73808f56a3c0032bd65c23`
- [Reader](kb13_history_score.py) SHA-256 `7ccd685f0f4a9d9904577e2626c006b9e043673fac4569c729cc21d775ce7c0f`
- [Full report](kb13_history.json) SHA-256 `809bf34fff58cfb964b522e1b880c4d67a5a4ccd31e974149fb52d2513d2449b`

Under the [CPU rules](KB13_HISTORY.md), run `kb13_history.py P C /tmp/FRESH/replay`, independently hash its complete.json as H, then run `kb13_history_score.py /tmp/FRESH/replay H` to stdout. The report includes attrition, conditional and per-start estimates by pilot, decision, subset and rival.
