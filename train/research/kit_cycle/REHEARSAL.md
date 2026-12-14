# KS05 · Can the two-kit actor keep Brawl with direct practice?

[KC09](KC09_RESULTS.md) found that the joint policy and the consolidated student both lost more than five points against ordinary training on the four Brawl triples. Rehearsing only random triples with a founder teacher left that loss intact. Keep the specialist approach, now with a controlled dose of Brawl and unrelated games during reward training. This trial trains three single policies. It does not perform distillation.

## Matched training

All three start from BR01 27579, fresh optimizer, fixed step-zero opponent in both banks, seed 134927, 111 maps, both seats D0, repeat four, 10,800 ticks, 192 workers, FP32. Use the original KS04 trainer, observation writer 112, action flags zero and 10,000 updates at 24,576 learner decisions per update. Use only final endpoints. Total 737,280,000 learner decisions. No resumed state.

| Job | Roll starts | Bow starts | Brawl starts | Other starts |
|---|---:|---:|---:|---:|
| joint | 128 | 128 | 0 | 0 |
| mixed | 96 | 96 | 32 | 32 |
| ordinary | 0 | 0 | 0 | 256 |

Counts refer to the 256 lineup rows, sampled at reset. Use 32 copies of each film counter plus 192 distinct random defender multisets excluding every KS04 defender. All jobs share that exact column after one common shuffle. The 192 random defenders increase variety over KS04. Comparisons to KS04 cannot isolate this change from training randomness.

For each film family retain 16 rows per permutation with two of each counter per order. Split its last 32 rows evenly between unrelated and Brawl rehearsal, each with two copies of each counter. The joint arm keeps playing the target on these rows, cycling permutations with an offset of three on Bow. Mixed uses exactly the ordinary triples on the unrelated rows and eight starts per Brawl triple across families, all six orders plus two repeats, with one of each counter per Brawl triple. Use random.choices from the concrete training pool for unrelated triples and random defenders, allowing repeat abilities. Exclude all six target and Brawl multisets from unrelated learners. This isolates the combined replacement package. It does not separately identify the contribution of random and Brawl rehearsal. Measure actual games and decision exposure bounds after closure.

## Decision before any follow-up

The primary contrast is mixed minus joint on Brawl. Require at least +3 percentage points with positive paired lower bound and positive gains on both rivals. Also report mixed minus joint on both target families and unrelated. For nomination require mixed to gain at least +3 points overall with positive lower bounds against ordinary, KC05 and its own half-founder weight blend, and beat each on both rivals. Require positive overall point gains over the new joint and the KC08 student. Neither target below founder, neither unrelated nor Brawl more than two points below either ordinary or founder. Report the prior KC08 merge and a half-founder merge of the new joint as additional controls. No selecting substitutes on failure.

Use fresh games in a separately frozen panel with two fixed rivals, both reacting, balanced seats, six target orders, counter and random splits, all 124 maps, matched starting worlds and original KC09 family weights and uncertainty. Exclude all random KS04 and KS05 defender multisets from new random draws. Keep original Brawl orders as the retention test and check rotated Brawl separately. Brawl now has explicit practice and cannot serve as evidence for zero-shot transfer. Report late finishes as draws as well. One training seed only. Require independent replication for a strong claim. No live or human inference.

## Release

Only after both KC09 checks and independent raw review. From the repo root use the artifact venv with -B, single thread, TF32 disabled, no inherited BOPL settings, CUDA hidden for tests, check and verify. Run test_rehearsal.py and rehearsal.py check and independently audit the assignments. Record P before a single guarded rehearsal.py launch P on local CUDA 0. Exclusive GPU lock, PAUSE checks, disk and desktop guards with inherited two-minute grace before workers, four-hour service cap, two hours per worker, 16 GiB and no restart. No partial outcome reads, retries or chaining. After clean closure record complete.json SHA-256 T externally, then run rehearsal.py verify P T and rehearsal_counts.py P T on CPU and get independent review. Leave FM01 paused.

## Basis

[Multi-task Deep Reinforcement Learning with PopArt](https://arxiv.org/abs/1809.04474) describes unequal task contributions. Here we change the lineup mix and measure exposure, without adapting gradient weights. [Procgen](https://arxiv.org/abs/1912.01588) and its [training code](https://github.com/openai/train-procgen/blob/master/train_procgen/train.py#L16-L37) motivate separating practice from fresh evaluation distributions. The [Faynt announcement](https://x.com/coatol5/status/2110093868658205184) describes multiple characters in one model in a different game. None of these establishes a particular mix or predicts the size of a Bopl gain.
