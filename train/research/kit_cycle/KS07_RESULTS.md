# KS07 · Extra practice reached the intended slot orders

The targeted actor received **at least 952,960 more decisions with Drill before Bow** than mixed. It also had at least 827,392 fewer decisions on Roll / Beam / Platform. Both differences survive conservative accounting for every game reset between observations. This verifies the change in practice. [KC12](KC12.md) tests whether it improved play and retained the other kits.

[Training plan](KS07.md) · [Exposure by family and order](ks07_exposure.json) · [Bounds by slot order](ks07_order_bounds.json)

## What the actors practiced

Each job started from BR01 broad 27579 and used 688,128,000 learner decisions with seed 149021. Targeted changed 24 of 256 mixed assignments. All changed rows replaced Roll / Beam / Platform with orders of Bow / Mjolnir / Drill where Drill comes before Bow. All defender triples stayed fixed by row. That still changes which defenders each family faces. The comparison measures the whole recipe.

| Training subset | Mixed games | Targeted games | Mixed decisions | Targeted decisions |
|---|---:|---:|---:|---:|
| Drill before Bow | 215,664 | 332,657 | 50,965,248–92,111,488 | 93,064,448–149,585,792 |
| Bow before Drill | 216,080 | 222,166 | 70,882,688–112,730,624 | 75,602,688–118,725,376 |
| Both Bow orders combined | 431,744 | 554,823 | 129,796,608–194,263,424 | 181,435,008–252,275,584 |
| Roll / Beam / Platform | 431,242 | 332,914 | 272,619,904–338,514,816 | 213,168,768–271,792,512 |
| Brawl | 144,182 | 148,375 | 43,139,712–73,037,056 | 47,625,472–78,469,248 |
| Other | 142,939 | 147,076 | 148,960,768–180,271,872 | 151,747,712–183,936,128 |

The table counts completed games. Each relative order covers three permutations. For Drill before Bow, 176,686 mixed and 275,837 targeted games appeared at a recorded boundary. The remaining 38,978 and 56,820 were reconstructed from the reset stream. For each worker's 128 decisions between observations, count all 128 toward the lower bound if every possible assignment matches, and toward the upper bound if any matches. The last reset may have received zero decisions. Combined bounds use the union before counting. They need not equal the sum of separate bounds.

These are accounting ranges. They give no sampling uncertainty or evidence of a win gain. In particular, **the ranges for all Bow decisions overlap** despite the larger number of Bow games. Track slot order separately. [Prioritized Level Replay](https://arxiv.org/abs/2010.03934) adapts sampling as learning progresses. Its [rollout reader](https://github.com/facebookresearch/level-replay/blob/main/level_replay/level_sampler.py#L138-L188) distinguishes completed and partial episodes by step. Here the sampling table was fixed and we have only boundary observations. The [Faynt release](https://x.com/coatol5/status/2110093868658205184) describes broad coverage after several stages including human demonstrations. It provides no test of this allocation.

## Closure

| Job | Completed games | Boundary observations of distinct completed games | Reconstructed only | Minimum observed per row and seat | Entity candidates dropped / total |
|---|---:|---:|---:|---:|---:|
| Mixed | 1,150,107 | 1,025,504 | 124,603 | 1,253 | 336 / 1,390,547,905 |
| Ordinary | 661,576 | 627,889 | 33,687 | 826 | 529 / 875,901,225 |
| Targeted | 1,183,188 | 1,047,445 | 135,743 | 1,259 | 1,654 / 1,293,468,201 |

Ordinary spent the whole budget on other kits. All jobs reached 28,000 updates, 1,376,256,000 physical and 2,064,384,000 padded steps each. Both CPU checks and separate reviews of the raw traces and endpoints agreed. The reset reconstruction matched 16,128,576 worker boundaries, including the initial states. All three checkpoints were distinct and finite. Sidecars, all 843 metric records, 84,003 count records, pool states and host logs matched, with no swaps or resumes. The two opponent banks had founder load records. We have no independent device readback. Optimizer files were finite with Adam counter 56,000 and nonnegative second moments. Their hashes describe the observed files at review time, outside the original receipt. The four set overflow counters were zero in every job. The separate cumulative entity counters in the final pool states show the observation drops above.

## Reproduction

Service bopl-ks07 ran 10:13:40–13:23:12 ET on 2026-12-14, release 69304c3f, invocation `2b87cee32fb542afb02f4f8651ebf6b2`. Allocation SHA-256 `406a88db0e33b9c47448591891a291f3483d04353e83df01fbf3bc64cc527912`. Run from the repository root with the artifact venv on CPU, TF32 disabled, one thread and no inherited BOPL variables. Use a temporary directory for reconstructed outputs.

```sh
k=train/research/kit_cycle
d=$(mktemp -d)
P=cce47c89158c1be8f9bf965c2791ce92cd80202fe30c69e60d11b147a2bc9c40
T=4f5e7ce5a578f0b1a3753709b5c4bc5757a05f4516999d47b4ace4705c4848e8
E=b32814ca51f4d1f231dc01d213cbe88a492238379890be680c25f4dcf9d2c0ad
python -B "$k/ks07.py" verify "$P" "$T"
python -B "$k/ks07_counts.py" "$P" "$T" > "$d/counts"
python -B "$k/ks07_order_bounds.py" "$P" "$T" "$d/counts" "$E" > "$d/orders"
cmp "$d/counts" "$k/ks07_exposure.json"
cmp "$d/orders" "$k/ks07_order_bounds.json"
```

The [supplementary reader](ks07_order_bounds.py) checks the combined Bow bounds and completed games against the registered count report. Its [test](test_ks07_order_bounds.py) exhausts 480 small examples, including multiple resets and repeated boundaries. Output SHA-256 `b5183b150403635ac90e7353cbbfcb4b306a65a1cc4a7015455d6e323bd725f4`.
