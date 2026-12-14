# KS06 · More specialist practice with rehearsal in every teacher

[KC10](KC10_RESULTS.md) recovered Brawl on both slot orders, but the shared actor gained only 1.81 points over ordinary and 1.25 over its midpoint. [KS04](LONG_RESULTS.md) split learners had only 122.88M decisions each and no direct retention practice. Test whether two specialists that also rehearse can supply a stronger teaching signal than a longer shared run. Keep the ordinary control matched. Separate reward training, teacher qualification and student evaluation.

## Matched local training

Start every job from BR01 broad 27579, a fresh optimizer, the founding snapshot fixed in both opponent banks, 111 maps, 192 workers, FP32, D0 repeat four, writer 112 and the same reward as KS05. Use seed 141619 in all four arms. No optimizer or league continuation. Use the same 491,520,000-decision schedule for every arm, constant learning rate and unchanged entropy half-life. The specialists stop halfway through that schedule. No swaps, picks or intermediate checkpoint selection. Set each swap threshold to 491,520,001.

| Job in order | Updates | Decisions | Roll / Bow / Brawl / other starting rows |
|---|---:|---:|---:|
| Mixed | 20,000 | 491,520,000 | 96 / 96 / 32 / 32 |
| Ordinary | 20,000 | 491,520,000 | 0 / 0 / 0 / 256 |
| Roll | 10,000 | 245,760,000 | 192 / 0 / 32 / 32 |
| Bow | 10,000 | 245,760,000 | 0 / 192 / 32 / 32 |

The two specialists together cost one shared job in learner decisions. Across all four jobs the cost is 1,474,560,000. Use the exact KS05 mixed and ordinary tables. For each specialist keep the mixed table's defender column and all 64 rehearsal rows. At each film row use the chosen specialist's kit in the original permutation index. Each specialist gets all 192 film matchups, 32 per slot order including four of each counter. Consequently specialists see more distinct defenders per target than mixed. This comparison estimates the effect of the whole recipe, including that difference and separate optimizers. Estimate actual games and conservative decision bounds by family. Across studies the seed and schedule also change.

## Decisions after closure

Freeze a separate panel with fresh games and all six orders on each film kit, both seats, all 124 maps, D0 and repeat four, two reacting rivals DC01 broad 12881 and R2, fixed counter on a quarter of target starts. Keep random opposing triples disjoint from KS04 and KS05 training defender multisets. Use both original and rotated Brawl orders, with all six permutations on shared starts for the slot diagnostic. Report random unrelated kits, late finishes from tick 6,960 as draws, early contribution through tick 600, seats, orders and rival splits. Keep original-order Brawl separate. Use equal-weight means across maps with paired 1.96 SE widths. No pooling with KC10.

The primary teacher test is the equal-weight mean of Roll specialist minus mixed on Roll and Bow specialist minus mixed on Bow. This calculation uses two actors and cannot qualify as a single policy. For a specialist to replace the mixed teacher on its target require at least +2 points over mixed, positive paired lower bound and positive differences on each rival, plus at least +3 over ordinary and no order below founder by more than five points. With neither specialist eligible skip split distillation. Otherwise use each qualifying specialist on its family, mixed on the other film family and Brawl, ordinary on unrelated kits. Test the consolidated student on new starts against the exact initialization blend, a simple two-specialist average, mixed, ordinary, founder, KC05, KC08 and KS05 mixed. Account for all teacher and student training separately.

Mixed is the only direct candidate from this training. For it and any later student, require an equal-weight Roll, Bow and unrelated gain of at least three points with positive paired lower bounds over ordinary, KC05 and the candidate's own cheap merge (half mixed and half founder for direct mixed), and positive gains on each rival against all three. Require positive overall gains over KC08 and KS05 mixed and for any student over KS06 mixed and the simple specialist average. Neither target below founder. Unrelated and original Brawl each within two points of or better than both ordinary and founder. Require independent retraining and new evaluation before confirmation. No human inference.

## Release

Local desktop only after both KC10 checks and independent raw review. In the artifact venv from repo root, CUDA hidden, TF32 disabled, one thread, no inherited BOPL variables, use python -B on test_scale.py and scale.py check. Obtain independent review and record the resulting pin P before a single guarded scale.py launch P on CUDA 0. Use exclusive GPU lock, disk and PAUSE checks, 120 s desktop grace between jobs, 16 GiB service limit, five hours total, two hours per job, no restart or partial reads. Leave interrupted reservations sealed. After clean closure externally record complete.json SHA-256 T and run scale.py verify P T and scale_counts.py P T on CPU. Independently check exposure and endpoints. No automatic follow-on. Keep FM01 paused.

[Distral](https://arxiv.org/abs/1707.04175) studies interference and sharing across task policies. Here the specialist jobs are independent and share rehearsal tasks. [RSL-RL](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/distillation.py#L121-L145) illustrates querying teachers on student trajectories for the conditional transfer stage. The [Faynt release](https://x.com/coatol5/status/2110093868658205184) reports broad character coverage in a different game. These sources supply no evidence of a gain here.
