# E01 · reject the learned selector

[Preregistered](../effect_fit/PLAN.md) at `7e27432a`, [complete receipt](report.json). No new simulation. Fit on 12,237 roots from 93 maps and scored on 3,944 roots from the remaining 31 maps (124 games). **Not game outcomes**: equal-game means of paired differences in the privileged six-decision return estimate, with empty games retained. Each ensemble averages scores across three seeds before choosing an action.

| Effects minus | Difference | Simultaneous family-95% bounds |
|---|---:|---:|
| Unmodified sampled action | −.024951 | [−.079391, −.001839] |
| Uniform nonraw at the same override times | +.014440 | [+.000598, +.043738] |
| Highest actor prior including raw | −.024962 | [−.079396, −.001847] |

Effects overrode 49.28% by equal-game weight, prior only 0.68%. Effects lost vs raw in generalist (−.043741) and stress (−.006161). It did better than random changes but worse than leaving the policy alone. Adding auxiliary predictions to State gave +.007836 [−.006241, +.031476] pointwise; no reliable advantage. **Stop this line**: no post-hoc threshold, seed pick, more labels or new matches on these results.

Recheck locally, without fitting. This re-admits E00, checks the manifest, hashes all nine fits and their fresh CPU predictions, reproduces the full report, and separately reduces the three primary contrasts and bootstraps the gates from individual rows.

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 BOPL_RL_FORM_BODY=1 BOPL_QUIET_OVERFLOW=1
unset PYTHONOPTIMIZE PYTHONPATH BOPL_RL_ABILITY_SPAWNS BOPL4_ABLATE BOPL_AGENT_SHADOW_SOURCE
nice -n15 taskset -c 9 native/artifacts/rl/venv/bin/python -B train/research/effect_audit/verify.py
```
