# KS03 · equal game counts gave Roll more practice

The [joint table](ORDERS.md) assigned each family exactly half the rows. Roll took 49.9% of the joint policy's completed games and **at least 55.04% of its decisions**. Compared with the separate policies, joint got at least 3,716,992 extra Roll decisions and at least that many fewer Bow decisions. That is 10.08% of a specialist's budget. A later win for either setup could reflect this difference.

| Learner | Decisions | Finished games | Boundary witnessed | Reconstructed only | Minimum witnessed per row and seat |
|---|---:|---:|---:|---:|---:|
| Roll | 36,864,000 | 47,862 | 44,909 | 2,953 | 54 |
| Bow | 36,864,000 | 73,071 | 64,556 | 8,515 | 82 |
| Joint | 73,728,000 | 116,448 | 105,879 | 10,569 | 137 |
| Ordinary | 73,728,000 | 73,155 | 69,346 | 3,809 | 89 |
| Total | 221,184,000 | 310,536 | 284,690 | 25,846 | |

[Reconstruction](order_counts.py) · [Counts by order](ks03_exposure.json) · [Teacher screen](QUALIFY.md)

Joint completed 58,109 Roll and 58,339 Bow games. Each 128-decision interval for each worker has a range of possible deals, including any unused reset at its end. Count it toward the Roll lower bound if all those deals used Roll, and toward the upper if any did. That yields 40,580,992–47,683,712 Roll decisions and 26,044,288–33,147,008 Bow decisions. These are deterministic bounds conditional on the reconstructed streams. Ordinary drew neither target multiset among its 256 learner rows. All four jobs used the same defender column, 111 maps and one seed. Each worker boundary agreed with the replay. Sampled packing overflow counters were zero in all four jobs. They do not cover every step.

## What the film tells us

[Fixed history](film_orders.py) · [Choice probabilities](film_orders.json) · [Paired replay](opportunity.py) · [47 cases](opportunity.json)

On the unchanged round-one history at tick 2,220, the Roll specialist assigned a full release probability of 2.65e−7. The founder assigned 3.50e−7, joint 1.16e−9 and ordinary 7.20e−9. All are effectively zero. They saw the same past actions. This says little about how often they would reach that state.

Replaying the 47 previously triggered KB03 starts out of 992 on CPU reproduced both outcomes and terminal times in all 94 games. Both arms had identical actor observations at the intervention. All 47 had zero ground samples along the line to the rival, so this terrain check cannot separate good releases from bad ones. No trigger was the first observed active Beam decision. In all 41 pairs still running four ticks later, both arms still showed Beam active. At eight ticks, 36 of 37 surviving pairs showed Beam active only in the unedited arm. The remaining pair showed it active in both. The input changes before the sampled active flag clears. Missing slots are recorded as null and completed games stop contributing.

Within 180 ticks the unedited arm had 26 wins, nine losses and two draws. Releasing had 11 wins, six losses and one draw. Final points were 29 and 28 respectively. Even among 34 approaching boxes the edit lost half a point. For the 14 triggers whose sampled input direction did not face the rival, it gained one point with three better and two worse. These small retrospective splits do not justify a rule or an imitation target. A training signal would need paired future value across multiple decisions, including the immediate wins an interruption gives up.

## Implication for consolidation

[Ghosh et al., appendix A](https://arxiv.org/pdf/1711.09874) matched the joint baseline to the sum of specialist simulation steps. [Sodhani et al.](https://arxiv.org/pdf/2102.06177) report steps per task. Their [MTRL loop](https://github.com/facebookresearch/mtrl/blob/main/mtrl/experiment/multitask.py#L222-L253) inserts one transition per included environment per vector step (file blob `0129824111518f9281a131cfb6abf801f6e56e46`). KS03 matches the sum but task choice happens at reset here. For a student, measure each family's active decisions and normalize each family's loss separately in every minibatch. For a later RL comparison, adjust start proportions prospectively and measure the resulting exposure.

The [Faynt announcement](https://x.com/coatol5/status/2110093868658205184) describes one model playing all 26 characters. Its [paper](https://arxiv.org/abs/2610.02144) discloses Fox-only mirror RL, unequal delay in the main bot comparison and a separate zero-delay comparison. That supports retaining other kits and matching delay explicitly. It does not isolate a causal effect of specialization.

## Local reproduction

KS03 ran 2026-12-13 19:59:55–20:20:39 ET, invocation `1e951be86b044510bd9aa7f360cb74f1`, allocation SHA-256 `b367eeb9be99f3aee123fbaaeb9452d9e275bf86c268cbad39ab284bac69d94b`. Separate CPU review matched all 48 receipt outputs, four endpoint and sidecar pairs and the worker trace. Training was not repeated. Use the artifact venv from repository root with CUDA hidden, TF32 off, a single CPU thread and no inherited BOPL settings.

```sh
d=train/research/kit_cycle
T=9b22eab539530fbb2b9d4e5cb7a6b3bab4a61fcdfe480a41657ef5b8b1525b8f
python -B "$d/orders.py" verify 0f5f4b03622b43392df60587a741d00db89d046f01f51cf321a3a327d3745187 "$T"
python -B "$d/order_counts.py" ks03 "$T" | diff -u "$d/ks03_exposure.json" -
python -B "$d/film_orders.py" | diff -u "$d/film_orders.json" -
python -B "$d/opportunity.py" | diff -u "$d/opportunity.json" -
```
