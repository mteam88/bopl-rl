# KQ01 · hold both families

**The two specialists earned 3.5 more points than joint training in 2,976 games per approach.** That is +0.118 ± 2.059 percentage points. The Roll teacher came close, but neither family cleared the [frozen criteria](QUALIFY.md). Skip KC07. The pair of specialists is a diagnostic and could not be played as one actor.

[Training and exposure](ORDERS_RESULTS.md) · [All cells and paired differences](qualify.json) · [Independent scorer](check_qualify.py) · [Seat and late checks](seat_check.py)

| Kit | Founder | Ordinary | Joint | Specialist | Specialist − joint, pp |
|---|---:|---:|---:|---:|---:|
| Roll / Beam / Platform | 71.61% | 71.64% | 72.88% | 74.06% | +1.18 ± 2.80 |
| Bow / Mjolnir / Drill | 61.93% | 61.63% | 63.44% | 62.50% | −0.94 ± 3.23 |
| Both targets | 66.77% | 66.63% | 68.16% | 68.28% | +0.12 ± 2.06 |
| Unrelated | 58.50% | 59.07% | 57.36% | — | — |

Every single family cell has 1,488 games. Pooled specialist wins/losses/draws were 2,006/918/52 versus joint 2,014/933/29. Draws count half. Treating every result at or after tick 6,960 as a draw leaves +0.29 ± 2.02 pp. Joint lost 1.71 ± 3.19 pp to ordinary on unrelated kits. Half-widths use 1.96 paired map-cluster standard errors. They cover fixture noise, with one training draw and two fixed opponents. KQ01 matched actors on each start but order and rival varied together within map.

## Why hold Roll

Roll gained 2.453 ± 2.495 pp over the founder, a lower bound of −0.042. Its gains over ordinary and joint were +2.42 and +1.18. Versus founder it improved on both opponents (+1.81 against the founder and +3.09 against K2), recorded counters (+1.88) and random defenders (+2.64). The six order differences ranged from +0.20 to +4.84, with 248 games per order. These are encouraging directions with considerable uncertainty.

The result depended heavily on seat, +4.77 on seat zero and +0.13 on seat one. Removing one map would move the lower bound above zero in 37 of 124 deletions. Roll had 93 late losses against 75 for the founder. Treating late games as draws gives +3.125 ± 2.328. The seat and map checks are exploratory. Keep every map, both seats and the original rule.

## Why hold Bow

Joint was ahead of the Bow specialist. Its +1.51 ± 2.97 over the founder had a negative lower bound. It lost to the founder on three of the six orders. Its +2.62 against the founder opponent and +0.40 against K2 concealed −2.62 on seat zero and +5.65 on seat one. With late games recoded it gained just 0.91 points overall. The specialist itself gained +0.57 ± 3.45 over founder and lost on four orders, K2 (−1.21) and random defenders (−0.63). Its large +9.88 on one order does not justify selection.

## Receipts

Local offline simulator only. Both policies reacted at D0, repeat four. No deployment or human inference. Service bopl-kq01, invocation 096ea55dfb40491ca64d3ae8e85efb8c, 2026-12-13 20:38:51–20:48:44 ET. All 66 batches closed. Both CPU implementations and a separate reviewer agreed on the decision. The checks reconstructed assignments and scores from saved outcomes without rerunning the games. The score SHA-256 is `aa9270972d1758ecfdcf8ec3666f9c596f9710127d4081127a505b271bb1c180`.

From repository root, local artifact venv, single CPU thread with CUDA hidden, TF32 disabled and no inherited BOPL settings

```sh
d=train/research/kit_cycle
T=9b22eab539530fbb2b9d4e5cb7a6b3bab4a61fcdfe480a41657ef5b8b1525b8f
P=1b0b340e77afd8478181bc7573c139e73f33770a7b22f23481427f08846706e9
R=382b5935f905f38cfb0d490e6091ee0221721c7f387f0b32fce3f5f26bd99b96
python -B "$d/qualify.py" verify "$T" "$P" "$R"
python -B "$d/check_qualify.py" "$R"
python -B "$d/seat_check.py"
```
