# Does the 142B ranker pick better actions when given more ability choices?

**Yes near retrospectively identified losses; unknown in ordinary play.** At five fixed leads before the raw bot lost, replacing prior samples with single-slot alternatives improved mean net wins at 32 decisions by **+0.117 [0.039, 0.197]** vs the native menu. The selector used the same one six-decision rollout per candidate in both arms. It never knew the original loss or actual opposing move. We measured fresh simulated terminals, **not** the critic's own scores. This is a development result about one-action interventions, not a change in whole-game win rate.

## What changed in those forks?

[Protocol](PROTOCOL.md) SHA-256 `84f9c6481839aac07550d741335e822bf5f12cfdc660ec5001e7d055e08f12f9`, frozen before scoring. 32 new raw games, 29 with a clear winner, 145 losing-seat decisions × 2 fresh continuations = 290 paired endpoints. Each menu had the same raw action, a no-cast option (often raw itself), four total choices, and raw-first tie breaking. Native filled from the corrected Gumbel joint prior; diverse prioritized shuffled single-slot proposals with conditional aim. Both used the same random numbers within each rollout, but separate streams for ranking and testing. Win +1, loss −1, all other endpoints 0. No losing-seat test timeout.

| Action | Wins | Losses | Draws | Ongoing | Credited kills | Net wins / 290 |
|---|---:|---:|---:|---:|---:|---:|
| Raw sample | 4 | 221 | 3 | 62 | 7 | −217 / 290 |
| Native selected | 4 | 214 | 3 | 69 | 6 | −210 / 290 |
| Diverse selected | 14 | 190 | 3 | 83 | 15 | −176 / 290 |

Of 214 native losses, 182 remained losses, 7 became wins and 25 were still running at 128 ticks. Eight native ongoing games became losses; three became wins. **An extension past the cutoff is not a save.** Net differences were nonzero in 16/29 games. The extra nine credited kills came from only four games with nonzero kill differences. Paired 95% intervals resample whole games 5,000 times within kit track; the same games supply multiple leads, seats, menus and continuations. No independent training-seed uncertainty is captured.

## Can the selector exploit this menu, or is the menu simply better?

- Over the same losing-seat roots, a uniform pick from the diverse four averaged −201/290 in expectation, vs −176/290 selected: **+0.086 [0.028, 0.154]**. Native's advantage over its own uniform pick was +0.013 [−0.009, 0.036]. Against raw, diverse gained +0.141 [0.065, 0.221], native +0.024 [0.000, 0.048].
- Some diverse choice outscored raw on the two new streams at 44/145 roots, vs 14/145 for native. This uses hindsight and is biased upward. The actual diverse choice beat raw at 25 roots and lost to raw at 5; native did so at 7 and 2. [Secondary](SECONDARY.md) two-way cross-fitted selection on the streams (one picks, the other tests) improved over raw by +0.190 [0.113, 0.275] diverse vs +0.034 [0.006, 0.071] native. Not a deployable policy.
- At 78/145 losing roots, **none** of eight ranking rollouts saw any win/loss, kill or death; selection was by discounted critic alone. Here diverse minus native was +0.103 [0.000, 0.204], suggestive but inconclusive. The full result cannot be attributed solely to the critic. Before tick 6,960 at the root the contrast was +0.176 [0.050, 0.300] (85 roots), later +0.033 [−0.013, 0.091] (60). These splits are descriptive, not a test of interaction.

## Where this could fail

| Other stratum | Games | Roots | Diverse − native mean net wins [95%] | Nonzero games |
|---|---:|---:|---:|---:|
| Original winning seat at matched leads | 29 | 145 | −0.017 [−0.053, 0.016] | 10 |
| Uniform within seat/game | 32 | 128 | +0.012 [−0.027, 0.063] | 8 |
| Raw slot activation | 32 | 120 | +0.033 [0.008, 0.068] | 5 |

These samples overlap. Ordinary roots are underpowered: 230/256 diverse endpoints remained ongoing. Diverse requested a slot at **71/128** uniform roots vs **11/128** native, *not* necessarily activating it. Repeated deployment could waste cooldowns, compromise positioning or fail against other policies. No score above estimates that trade-off. Both seats were the same frozen model, trained at delay nine but evaluated with zero artificial delay. Exact simulator world/RNG, opponent rows and recurrent state, plus privileged critic and search rewards without the training style bonus make this an oracle diagnostic, not fair human evidence.

**Next:** compare fixed raw/native/diverse policies prospectively on fresh paired **whole games** against different opponent families at zero delay, scoring draws, duration and sudden-death sensitivity. If always-on search is too expensive, test a predeclared gate using only current signals, with identical gating and a raw fallback in both menus. Never gate on a future loss. Do not start another large distillation based on these forks alone.

## Checks and reproduction

[Raw records](pilot.json), [metrics](metrics.json). 33,050 raw decisions, 529 unique seat-roots, no raw observation overflows. Unmodified and probed histories matched on every game; smoke also hashes observations and masks. All sampled raw activations agreed with real steps; RNG/recurrent hashes, legal masks, forward and terminal counts and duplicated raw rollout states passed. Across 760 exact tuple pairs, scores and endpoints matched. Of 4,232 rank rollouts, 3,349 ended with no reward and 883 were terminal. Terminal scores matched discounted outcomes plus kill/death changes within 6×10⁻⁸, allowing the event on the preceding decision when the terminal flag came one tick later (220 such cases). [Audit](audit.py) checks consistency, not an independent engine implementation.

From the repo root, using the same dependencies as `../proposals/` and no installed library changes:

```sh
d=train/research/rank_retest
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$d/run.sh" --count 32 --out "$out/pilot.json"
nice -n 15 python "$d/audit.py" "$out/pilot.json"
nice -n 15 native/artifacts/rl/venv/bin/python "$d/report.py" "$out/pilot.json" > "$out/metrics.json"
```

CPU only, one low-priority thread, ~138 CPU seconds for the 32 games here. `run.sh` without arguments runs only smoke. Each root records `menu` as native indices 0–3 then diverse 4–7, each `[aim, buttons, hold]`; `chosen` contains the two selected indices. `ranked` and `tested` store `[status, credited kills, elapsed ticks, deaths]` at each endpoint (−1 loss, 0 ongoing, 1 win, 2 draw, 3 timeout). `scores` are used only to choose actions. Omitted event counters in `metrics.json` are zero. The audit checks source hashes, so run it on the matching revision.
