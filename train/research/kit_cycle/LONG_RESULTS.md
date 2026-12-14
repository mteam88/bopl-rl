# KS04 · train longer and adjust starts

All five [registered jobs](LONG.md) closed. All started from BR01 27579. The two shared policies each spent as many learner decisions as the two specialists together. They received different amounts of practice on each family.

| Learner | Decisions | Finished games | Witnessed | Reconstructed only | Min witnessed per row and seat | Source-tagged entity rows dropped / candidates |
|---|---:|---:|---:|---:|---:|---:|
| Roll | 122,880,000 | 164,638 | 154,473 | 10,165 | 234 | 127 / 316,733,804 |
| Bow | 122,880,000 | 270,326 | 234,354 | 35,972 | 336 | 24 / 223,468,881 |
| Joint | 245,760,000 | 432,037 | 388,162 | 43,875 | 526 | 375 / 567,946,396 |
| Tilted | 245,760,000 | 437,785 | 391,527 | 46,258 | 563 | 191 / 543,693,630 |
| Ordinary | 245,760,000 | 247,144 | 233,728 | 13,416 | 301 | 493 / 325,473,400 |
| Total | 983,040,000 | 1,551,930 | 1,402,244 | 149,686 | | |

Joint completed 215,856 Roll and 216,181 Bow games. It spent 137,673,856–163,914,496 decisions on Roll, at least 14,793,856 more than the specialist. Tilted completed 174,154 Roll and 263,631 Bow games. Its 114,592,128–140,206,592 Roll decisions include the specialist budget of 122,880,000. The bounds overlap. Tilted could still have spent slightly more on Roll than joint. The changed defender mix also matters.

[Exposure by order](ks04_exposure.json) uses every 128-decision interval on all 192 workers. Count an interval toward the lower bound if every possible deal is Roll and toward the upper bound if any is. The final reset may not yet have received a decision. These bounds follow from the reconstructed streams. They have no sampling interpretation.

The entity column sums the final pool counters for [source-tagged rows](../../bopl_puffer.h#L538-L547) across abilities. Sampled last-forward packing counters were zero in all jobs. They cover only part of training. The [ability_activations counter](../../bopl_puffer.h#L1999-L2007) can increment for a held button. It cannot establish cast success.

The official check, a second CPU reconstruction and independent review agreed on all five final endpoints, 7,680,960 worker boundaries and the exposure counts. These checks use host traces and saved files. They cannot establish device bank contents or strength. Proceed to [KQ02](KQ02.md) only under its separate release.

## Receipts

Dec 13 2026, 20:52:58–22:28:07 ET. Service bopl-ks04, invocation `4da035ed78524110a9b1dbda47cee326`, allocation `a52592d7a971ff89e2f3d13cffbae6d0832b64542dfa497d5212fe732ee88834`. Reproduce from repository root in the artifact venv, single thread, CUDA hidden, TF32 disabled, no inherited BOPL settings.

```sh
d=train/research/kit_cycle
T=e763bac2618933932c7c30cfbf70471d324e8a305040ab47381ca2afe6b93e50
python -B "$d/long_run.py" verify 4b0da1f4e5e1bc5babaf5e578fb270a43507938a022d26719b6fe014b94ecbc9 "$T"
python -B "$d/order_counts.py" ks04 "$T" | diff -u "$d/ks04_exposure.json" -
```
