# Does the 142B policy respond to hidden-rival fields?

**Yes, on these fixtures.** Changing one hidden Bow charge scalar moved the
policy's aim. Moving three hidden Drill hitboxes moved the button distribution.
This is sensitivity of the frozen EMA, not evidence that it wins more games, or
that a person couldn't infer those details.

## Measured 2026-12-12

Ranges over **four deterministic instances per edit**: two caster seats × two
closely related simulator builds. Every pair has identical history through the
preceding decision, advanced only on the candidate filtered observations. Each
edit is made separately to an ABI copy and re-encoded; no edit is rolled forward.

| Edit to current state | Stock joint TV | Stock button TV | Stock mean stick shift | Filtered joint TV |
|---|---:|---:|---:|---:|
| Tick 192: Bow charge 1 → 0, active unchanged | .533–.998 | <5e−8 | .222–1.988 | 0 |
| Tick 192: Platform timer → 0 | .295–.338 | <2e−7 | .057–.219 | 0 |
| Tick 408: three layer-18 Drill hitboxes x +4 | .220–.449 | .220–.449 | .066–.123 | 0 |
| Tick 236: deactivate fired Bow projectile | .250–.291 | .000049–.069 | .032–.035 | .099–.114 |

- The first edit changes exactly one encoded stock scalar. The timer can affect
  several derived fields. The three private edits yield identical filtered rows,
  decoder and next recurrent state in **12/12** cases. The independent projectile
  disappears from both writers and still changes the filtered policy **4/4**.
- Repeating each pair with its shared history advanced on **stock**, not filtered,
  inputs also changes stock joint TV: .700–1.000, .347–.718, .431–.696 and
  .249–.287 respectively. Sensitivity is not unique to the filtered history.
- **652/652** actor inputs matched the evaluator before filtering, excluding
  the privileged critic block. Poisoning that block never changed the actor
  decoder or recurrence. **528/528** non-hidden prefixes had identical rows and
  same-history decoder; **124** prefixes met the writer's hidden predicate.
  With separate recurrent histories, differences can persist after visibility
  returns. Never compare post-exposure decisions as if history were matched.

## Reproduction

From the repo root on the research host with existing artifacts (digests in
`report.json`; source base `8e484b08e7a6e82ee5efaded19fe48c3bcdf7659`):

```sh
P=native/artifacts/rl/venv/bin/python
R=train/research/scene_effect
nice -n15 taskset -c 9 "$P" -B "$R/test_probe.py"
nice -n15 taskset -c 9 "$P" -B "$R/probe.py" | diff -u "$R/report.json" -
```

CPU native actor only, v4 ablation 112, D0, four ticks/decision. Uses the
[public_scene](../public_scene/README.md) scripts, map 0, seed 17440071 and
pre-reduction filter. The scripted caster uses direct flags 7. The forced-idle
observer uses the EMA's legacy flags 0 and the evaluator's actual all-legal
mask, **not** the fixture's direct-action mask. No policy output drives the game.

`probe.py` expands all 16 native conditional aim blocks. It computes
`P(buttons) P(aim | buttons) P(duration)` at temperature 1 in float64 over
20,480 outputs, not sampled or greedy actions. Total variation (TV) is half the
L1 distance, 0 identical to 1 disjoint. High TV can arise from small shifts in a
sharp aim distribution, so `stick_l2` also measures the Euclidean distance
between mean sticks (0–2; neutral is the origin, other 255 bins unit vectors).
`stock` and `filtered` compare original vs edited rows using the **same filtered
history**; `stock_history` changes only the common history for the stock pair.
`current` and `cumulative` compare the whole filtered vs stock view with shared
and separate histories respectively. The latter mixes timing and content.

## Limits and next test

These are deliberately artificial single-state edits, not physically matched
trajectories. Neither the eight scripts nor their prefixes are independent game
samples. The filter removes more than the edited fields (including potentially
public kit information); applying it after training can be out of distribution.
The writer's fade rule is not a measurement of screen, HUD or audio cues.
Do not use the results to estimate a win-rate effect or certify fair play.
Next, define observable cues with observer-side footage, retain previously known
kit information, test non-idle histories and verify the same filter before all
reductions in packed training and live inference. Then train and test under the
same disclosure rules rather than handicapping an old checkpoint at evaluation.
