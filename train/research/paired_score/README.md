# One paired, six-seed development decision

`from train.research.paired_score import score; report = score.analyze(rows)`

`rows[(arm, training_seed, cell_name)]` is one ordered list of validated `gpu_eval` game dictionaries for the [anchor panel](../anchor_panel/README.md). **A = control, B = treatment. Every difference is B minus A.** In either arm the learner is participant `a` in the game record, even when seated second. The scorer reads no output directory and does not load actors or play games. It rejects missing/extra cells, wrong lengths, reordered or mismatched tasks and malformed result fields, including disagreement between timeout and the 10,800-tick cap. The caller must separately verify frozen input hashes, model identities, receipts and actual zero delay on both sides, including on resume.

## Estimand and inference

* Score each leg as 1 win, ½ draw (including timeout), 0 loss. Keep every leg. Each seed has 3 opponents × 4 scenarios × 124 maps × 2 seats = 2,976 games per arm. Each map and seat has equal weight within each scenario. Average `external_a` and `external_b` before averaging the three kit families (`iid`, `same`, `external`) equally. Average opponents equally, then the six matched training seeds equally. Equivalently the four scenario weights are 2:2:1:1. An unweighted ratio from the raw W/L/D totals is **not** the trial score.
* The six paired training-seed differences, not 35,712 games, are the inference units. Each seed also has a distinct evaluation tape, paired across arms; the differences include that variation. For the two-sided sign-flip test enumerate all 64 assignments, counting absolute sums at least as large as observed, ties included. Integer half-point numerators preserve exact ties. Under the null this test needs joint invariance to independent sign flips, e.g. independent symmetric zero-centered differences; a zero mean alone is insufficient. The minimum p is 2/64. A zero or mixed signs precludes passing at .05.
* Report the ordinary paired Student-t 95% interval: mean ± 2.570581835636305 × sample SD / √6 (df 5). Normal independent seed differences justify this interval; six runs provide little evidence for that assumption. A degenerate interval is marked `zero_variance`, not proof of certainty. This is one predeclared comparison, not familywise protection across adaptive trials or evidence against unseen humans.

## Advance only if all nine gates pass

| Gate | Required B−A, unless noted |
|---|---|
| `effect` | Overall score ≥ +2 pp |
| `sign_flip` | Exact two-sided p ≤ .05 |
| `interval` | Lower endpoint of paired 95% interval > 0 |
| `tracks` | Each of the three kit-family score differences ≥ −3 pp |
| `roles` | Neither external-kit ownership role loses more than 3 pp |
| `opponents` | Each of the three opponent score differences ≥ −3 pp |
| `late` | Overall rate of rounds ≥6,960 ticks rises by ≤5 pp |
| `timeout` | Overall timeout rate rises by ≤1 pp |
| `adjusted` | Overall score with every round ≥6,960 ticks rescored as a draw does not fall |

`advance` is the conjunction, not permission to replace the live bot. Floors and stall checks are point-estimate guardrails, not equivalence tests. `primary` includes `delta`, `seed_deltas` (string keys), `ci95`, `se`, `df`, `zero_variance`, `extreme`, `permutations` and `p_two_sided`. `overall`, `by_seed`, `by_track`, `by_opponent` and descriptive `by_external_role` report both arms and contrasts. Scores, rates and differences are **fractions**. Counts are unweighted physical games. Engagement is a recorded approach within 12 game units, not necessarily an attack. `engagement` includes all legs in its denominator; `mean_engage_s` is weighted only over legs with such an event and is `null` when none engage.

Synthetic tests only, from the repository root:

```sh
nice -n15 taskset -c 10 env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  native/artifacts/rl/venv/bin/python -B -m unittest train.research.paired_score.test_score -v
```
