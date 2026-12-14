# KS06 · The shared policy got more Roll practice

The [registered split](SCALE.md) gave the two specialists together the same 491,520,000 learner decisions as mixed. Even so, mixed got **at least 7,439,616 more decisions** on Roll / Beam / Platform than the Roll specialist. Bow / Mjolnir / Drill appeared in more games for the Bow specialist, but the decision ranges overlap by 769,152. A specialist saw 146 distinct defenders on its target versus 74 for mixed. [KC11](KC11.md) therefore compares whole training recipes, including different practice, opponent coverage and optimizer histories. Training alone cannot establish which plays better.

| Target | Actor | Starting rows of 256 | Completed games on target | Learner decisions on target |
|---|---|---:|---:|---:|
| Roll | Mixed | 96 | 301,217 | 193,893,248–239,983,616 |
| Roll | Roll specialist | 192 | 245,706 | 171,384,448–186,453,632 |
| Bow | Mixed | 96 | 302,953 | 94,438,912–139,772,032 |
| Bow | Bow specialist | 192 | 361,244 | 139,002,880–160,926,976 |

For each worker's 128-decision interval the lower bound counts the interval if every possible deal is in the family. The upper bound counts it if any deal is. A reset at the end might see zero decisions. These are conservative accounting bounds. They do not quantify sampling uncertainty.

The same imbalance appears in rehearsal. With 32 rows each, mixed played 100,933 Brawl games and 100,549 unrelated games. Brawl took 6.72–11.01% of learner decisions and unrelated kits took 21.23–25.71%. If the specialists fall short, a future comparison can control the number of decisions per family directly.

## Training checks

| Arm | Learner decisions | Games | Witnessed | Inferred | Minimum witnessed per row and seat | Entity candidates dropped / total |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 491,520,000 | 805,652 | 721,794 | 83,858 | 926 | 1,185 / 986,042,121 |
| Ordinary | 491,520,000 | 476,853 | 452,702 | 24,151 | 576 | 47 / 649,983,788 |
| Roll | 245,760,000 | 327,442 | 303,903 | 23,539 | 430 | 139 / 555,298,598 |
| Bow | 245,760,000 | 481,653 | 418,618 | 63,035 | 509 | 426 / 378,334,162 |
| Total | 1,474,560,000 | 2,091,600 | 1,897,017 | 194,583 | | |

Both CPU checks and separate reviews of the endpoints and reset streams agreed. The reconstruction covered 11,520,768 worker boundaries and matched map totals. The four jobs started from BR01 27579 with seed 141619 and ended at distinct finite checkpoints. Sidecars, optimizer tails and 604 metric records passed review. The load witnesses and host logs show the founder in both banks with no swaps or resumes. There was no direct readback of the banks on device. The four set overflow totals were zero in every arm. The last column above uses the separate cumulative entity counters in each training pool's state, summed over abilities. Sparse metric samples alone miss the drops.

## Receipts

Service bopl-ks06 ran 04:44:27–06:59:33 ET on 2026-12-14, invocation `d608937b8ccb4b1b8652f7d60dc00cf8`, release 5289c5ab. Allocation SHA-256 `44ce740bb23b880abb5dae3d1ee36eb9abf3b22955d8ddeff07dbda35895d9be`. [Exposure](ks06_exposure.json) SHA-256 `4fa5fc283fa811d9db61171d5798aa592084b445a526308b3980b6062ca5cb14`. From the repository root use the artifact venv with CUDA hidden, TF32 disabled, one thread and no inherited BOPL variables.

```sh
d=train/research/kit_cycle
P=7ac46485c935109f9f47f3b0688b54b8331dcef857e9840ef79629653b3cc6c4
T=8dd45b94442f0e868d84f956dd3099a18a16557411b623a9c556f0f9c10b1149
python -B "$d/scale.py" verify "$P" "$T"
python -B "$d/scale_counts.py" "$P" "$T"
```
