# KS05 · Equal starts left Brawl with much less practice

The three [registered jobs](REHEARSAL.md) completed 245,760,000 learner decisions each. Both CPU checks and a separate reconstruction of the native reset streams agreed on 5,760,576 worker boundaries. All three final checkpoints were distinct and matched their sidecars. All started from BR01 27579. This verifies training exposure. The separate [KC10 panel](KC10.md) measures play.

| Arm | Games | Boundary witnessed | Reconstructed only | Minimum witnessed per row and seat |
|---|---:|---:|---:|---:|
| Joint | 422,723 | 379,727 | 42,996 | 470 |
| Mixed | 380,821 | 344,420 | 36,401 | 434 |
| Ordinary | 233,649 | 222,090 | 11,559 | 283 |
| Total | 1,037,193 | 946,237 | 90,956 | |

## Mixed practice

| Family | Rows of 256 | Games | Share of games | Share of decisions, bounds |
|---|---:|---:|---:|---:|
| Roll | 96 | 143,075 | 37.57% | 38.86–47.76% |
| Bow | 96 | 142,430 | 37.40% | 21.07–29.82% |
| Brawl | 32 | 47,512 | 12.48% | 7.01–11.08% |
| Unrelated | 32 | 47,804 | 12.55% | 20.33–24.58% |

For each 128-decision interval and worker, the lower bound credits a family only when every possible deal in that interval belongs to it. The upper bound credits all 128 when any possible deal belongs. The final reset may have received no decision. Bounds are conservative and correlated.

Even the minimum unrelated allocation (49,960,192 decisions) exceeded the maximum Brawl allocation (27,241,600) by a factor of 1.83. Roll also had more decisions than Bow in both mixed and joint. If retention fails, a future trial should distinguish the number of starts from the number of decisions. KS05 estimates the joint effect of replacing a quarter of the starting rows, with both Brawl and unrelated practice changed together.

## Receipts

Service bopl-ks05 ran 01:14:35–02:22:42 ET on 2026-12-14, invocation `341fafc3be964af8b285a7a63d83a9b4`, release c07f3bab. [Exposure](ks05_exposure.json) SHA-256 `2d74389424c4c5f38488fc4cf726d6653b9e5e74537e253dc0a3412acafb9bfc`. Use the artifact venv with CUDA hidden, one thread and TF32 disabled.

```sh
d=train/research/kit_cycle
P=cdf148aa0710583555be65299c1bed7ce88b9591bb574ef30b16e8054f57b04d
T=184ab4d3eb20e64826fff37f210cdfb8240ccad4aedea3bd1fde40f743f0ff20
python -B "$d/rehearsal.py" verify "$P" "$T"
python -B "$d/rehearsal_counts.py" "$P" "$T"
```
