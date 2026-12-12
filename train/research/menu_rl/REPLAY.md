# M00 follow-up · tighter baseline or different signal?

Exploratory, after M00. Don't mistake estimator efficiency for action quality.
[Fit](variance.py) a scalar correction to the pre-choice value baseline on the original first 62 maps.
For each game the target is the original proxy gradient, and the 14 vector regressors are
`sum_t phi_k(t) grad log pi(action_t)`. Features depend only on the pre-draw history (including
clock, running eligible count, proxy, track and raw sample), never future trigger count or length.
They have zero conditional score expectation for fixed coefficients. Center across fit games to
minimize gradient variance, normalize columns by centered norm, ridge .05. Apply **uncentered**
on the remaining 62 maps. Fit minimizes game-level, not cluster-level, variance. Report variance of
four-game map means, with 10k paired map resamples; project onto the original M00 direction.

[Results](variance.json): proxy trace 18.04 → 17.12, ratio .949 (95% .510–1.264);
projected variance .1299 → .1330. Adjusted signed derivative +.0292 [−.0579,.1222].
No clear improvement; don't scale the terminal-only experiment. This is one low-dimensional
baseline class and the split already informed development, not a general impossibility result.

[Replay](enrich.py) ran once, process CPU 392.55 s on CPU8. 496/496 games matched every saved
eligible menu, index, mask, feature and full action/telemetry history digest. Saved the single-seat
truth-zeroed input and actor y at eligible decisions only, and proxy values at all 407,472 decisions
plus a separate final terminal reward in each array. [Validation](replay_check.py) rechecks [receipt](replay.json),
all 496 hashes, eligibility, terminal, shape, finiteness, truth zeros and reconstructed selector features.
Keep private: these are structured simulator observations, not a public visibility contract.

From repository root, use the environment exports/unsets in `enrich.sh`, CPU only, nice 15:

```sh
py=native/artifacts/rl/venv/bin/python; d=train/research/menu_rl
"$py" -B -m unittest discover -s "$d"
"$py" -B "$d/variance.py" native/artifacts/rl/menu00 | cmp - "$d/variance.json"
"$py" -B "$d/replay_check.py" | cmp - "$d/replay.json"
```
