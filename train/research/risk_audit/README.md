# RP01 · reject this rescue student

**Zero interventions in 384 test games.** The frozen classifier ranked actionable roots above chance (grouped average precision 3.80%, prevalence 0.087%), but the calibration rule identified only a single sufficiently confident hit on 320 games. Its cutoff 0.9999392032623291 never fired on the test maps. No test threshold search, on-policy trial or deployment. There is no evidence about the quality of this ranker's *executed* alternatives on test, since there were none.

| Test slice | Games | Actionable / decisions | AP | Overflow games |
|---|---:|---:|---:|---:|
| All | 384 | 360 / 412,953 | 3.80% | 4 |
| Generalist | 192 | 208 / 286,233 | 4.22% | 4 |
| Stress | 192 | 152 / 126,720 | 4.35% | 0 |
| Seat 0 | 192 | 170 / 197,634 | 3.46% | 2 |
| Seat 1 | 192 | 190 / 215,319 | 4.57% | 2 |

All slices: trigger and best-hit recall 0%, precision undefined, false positives and overrides per game zero. Utility and advantage over same-trigger uniform both zero, map bootstrap [0,0] by construction, second contrast descriptive. Not a confidence bound for unseen games. Batched CPU inference 4.82 µs/decision excludes replay and menu generation; not a live timing. Retained all overflow games. Calibration: 1/336,921 decisions triggered (1 of 388 actionable); that singleton was a best hit. Training: 21,341 sampled ordinary, 3,213 no escape, 1,423 actionable.

[Locked plan](../risk_pilot/PLAN.md). One representational limitation: [packet](../risk_pilot/student.py) encodes `aim × τ/256` rather than neutral plus 255 directions `(aim−1) × τ/255` [in the game](../../bopl_puffer.h#L935). Not evidence this caused failure. Do not tune the cutoff. The loss treats any ordinary change as harmful even though those alternatives were never labeled. A new experiment must distinguish predicted rescues from *induced* losses and test real consequences.

`python3 -B train/research/risk_audit/audit.py` rechecks the externally frozen [calibration receipt](freeze.json) and [report](report.json), disjoint maps, balance, counts, utility and gate from per-game records. It does not re-score test inputs or reproduce AP. Invocation `2a54d76aa2f74b5fbeff632dee59ca72`, report SHA-256 `b563e4ce38d9aa1f2d8e5011f50f382efab4ce6753b6cd600a75039966b88a2d`, external freeze committed at `7bd5af33` before scoring. Closed 12:29:04 ET on December 12, 2026.
