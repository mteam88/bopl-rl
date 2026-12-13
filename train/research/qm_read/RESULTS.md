# QM01 · a direct win against the frozen training opponent

**Positive simulator diagnostic only.** All six BR01 continuation models (G) beat their shared 142B parent (B) on points with identical ordered kits. G scored **57.29% [52.37%, 62.21%]**, 799 wins, 582 losses and 107 draws in 1,488 games. The interval is the [registered](../mirror_cpu/README.md) approximate two-sided t interval across six training-plus-fixture units, not 1,488 independent observations. Same opponent G trained against, not an unseen opponent, an FM01 gate, a promotion or human evidence.

Both seats D0, repeat four. Linux q32 CPU shim, FORM_BODY off, no search. One random kit per map per unit, same world and physical sampler starts on seat reversal. This changes more than the kit assignment relative to [BR01](../br_oracle/RESULTS.md); scores cannot be subtracted to identify a mirror effect. No trajectories rerun in verification.

| G seed | W/L/D, 248 games | Points | Late as draw |
|---|---:|---:|---:|
| 27579 | 157/75/16 | 66.53% | 59.88% |
| 30518 | 129/103/16 | 55.24% | 53.02% |
| 38969 | 130/102/16 | 55.65% | 52.22% |
| 30381 | 133/101/14 | 56.45% | 53.83% |
| 38067 | 121/105/22 | 53.23% | 53.43% |
| 38683 | 129/96/23 | 56.65% | 53.83% |

- Seat 0: 395/297/52, 56.59%. Seat 1: 404/285/55, 58.00%. Pair mean scores 0, ¼, ½, ¾, 1 occurred 119, 25, 341, 38, 221 times respectively (744 pairs). 60 timeouts and 47 other draws with both winner bits set.
- Through tick 600: 127/83/15 per 1,488 starts. Sudden-death flag and ≥6,960 ticks identify **the same 863 games**. Recoding either as draws gives 54.37%; not two independent confirmations. All four registered checks pass.
- Observation overflow: 34 warned games, 68 first warnings. Counting every warned game as a G loss leaves 55.65%. Both actors showed entity drops in all 34; their histories differed in four. G/B: 33,786/33,792 decisions with drops out of 2,001,492 implied each. First warnings reached 51, but one game saturated [channel 5](../../bopl_rows_v4.h#L488) at 48 dropped rows on 507 decisions per seat (at least 96 counted entities including the 48 retained). No slime drops observed. This is not learner minibatch packing.

## Descriptive challenges after closure

- Contribution to the 7.29 pp edge over parity, using **all starts**: +1.48 through 600, +2.89 at 601–6,959, +2.92 later. Assign warned games losses and **other** late games draws: 53.16%, all six still above half. Not an estimate of uncapped play.
- Leaving out the highest-scoring unit gives 55.44%. On 1,396 games where the mirrored kit multiset appears on **neither** side of that G's 256 training rows, G scores 57.06%. Across the 13 maps excluded from G continuation (156 games) G scores 60.58%. No holdout claim for B's ancestry, no subgroup inference and no games removed from the primary.

## Reproduction

Scored service closed 2026-12-12 23:54:39 ET, invocation fc3fe08246e0477bb338d733e79f394e, 3h03m55s wall, 3h01m18s CPU. Partial overlap with FM01 training. Receipt SHA-256 f96e4220365105cbd7899e0c24f66bd4df80ecf754ebc7ceea2f6a860631d44a. The [production check](../mirror_cpu/README.md) and [independent reconstruction](../qm_oracle/README.md) agree exactly on the summary. A third, standalone review reproduced assignments, actors, counts and gates, not the binary or trajectories. Excluded smoke and repeated controls are not scored.

[Reconstruction](reconstruction.json) SHA-256 b8be4f9425f6f087530178efe7085b5cf547292bd61c04e81b9b0ca484827917. After both verifiers, reproduce the [descriptive checks](report.json) from the repository root with CUDA hidden:

    python3 -B train/research/qm_read/read.py | diff -u train/research/qm_read/report.json -
