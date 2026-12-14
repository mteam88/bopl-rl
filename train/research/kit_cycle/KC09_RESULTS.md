# KC09 · Consolidation improved both specialties but lost Brawl

The student beat ordinary training on both target kits and in all twelve order comparisons by point estimate. Its overall gain over the cheap weight blend was only 1.47 ± 1.04 percentage points. Brawl fell by 5.82 ± 2.54 points against ordinary. The two-kit teacher also lost Brawl. Neither candidate passed.

[Protocol](KC09.md) · [All results including 67 groups and failures](kc09_score.json) · [Next training test](REHEARSAL.md)

## Scores

Each policy played the same 17,856 assignments against DC01 broad 13137 and K2. Scores are percentages with one point per win, half per draw. Overall gives Roll, Bow and unrelated equal weight. Counts below are unweighted across these three families. Brawl is separate.

| Policy | Roll | Bow | Other | Overall | W / L / D | Brawl |
|---|---:|---:|---:|---:|---:|---:|
| Founder | 71.07 | 59.92 | 57.47 | 62.82 | 9943 / 5661 / 268 | 70.74 |
| Ordinary | 73.25 | 61.16 | 58.37 | 64.26 | 10204 / 5444 / 224 | 74.19 |
| Joint | 77.37 | 66.62 | 57.27 | 67.09 | 10746 / 4932 / 194 | 68.35 |
| Tilted | 77.12 | 67.52 | 56.97 | 67.20 | 10786 / 4920 / 166 | 69.08 |
| KC05 | 71.13 | 60.06 | 57.02 | 62.74 | 9948 / 5678 / 246 | 73.01 |
| KC08 starting blend | 74.61 | 65.41 | 57.12 | 65.71 | 10501 / 5172 / 199 | 70.94 |
| KC08 student | 75.87 | 67.37 | 58.30 | 67.18 | 10729 / 4922 / 221 | 68.37 |

124,992 games, 3,968 worlds. Per actor 5,952 starts per target, 3,968 unrelated and 1,984 Brawl. Repeated orders and seats share worlds. Widths below are 1.96 paired standard errors across 124 maps, conditional on the one training draw and two fixed rivals. Only simulator evidence, one native actor per seat reacting at D0 with repeat four.

## Gate decisions

| Overall difference in points | Student | Joint |
|---|---:|---:|
| vs ordinary | +2.92 ± 0.99 | +2.83 ± 0.91 |
| vs KC05 | +4.45 ± 1.01 | +4.35 ± 0.94 |
| vs starting blend | +1.47 ± 1.04 | +1.37 ± 0.95 |
| vs tilted | −0.02 ± 1.00 | −0.11 ± 0.93 |
| vs founder | +4.36 ± 1.09 | +4.27 ± 1.04 |

Both fell short of +3 against ordinary and blend, failed strict positivity against tilted and missed Brawl retention versus ordinary and founder. Student minus joint was +0.10 ± 0.97 overall, −1.50 ± 1.39 on Roll, +0.75 ± 1.75 on Bow and +1.03 ± 1.88 on unrelated. No evidence that the full student procedure improves materially on its teacher. With every finish from tick 6,960 counted as a draw, student gained 2.76 ± 0.94 over ordinary and 1.06 ± 0.96 over blend.

The student's overall gain over ordinary was +4.20 ± 1.37 against DC and +1.65 ± 1.31 against K2. Its gain over blend was +2.00 ± 1.44 and +0.94 ± 1.39 respectively. Joint's gain against ordinary was +4.85 ± 1.45 and +0.81 ± 1.25. On random defenders the student gained +2.82 ± 1.59 on Roll and +5.17 ± 2.10 on Bow over ordinary, compared to +2.02 ± 3.05 and +9.34 ± 3.33 on recorded counters.

| Target order index | Roll student vs ordinary | Bow student vs ordinary | Roll joint vs ordinary | Bow joint vs ordinary |
|---|---:|---:|---:|---:|
| 0 | +2.02 ± 3.49 | +6.70 ± 4.02 | +4.89 ± 3.06 | +6.55 ± 4.04 |
| 1 | +2.32 ± 3.43 | +2.77 ± 3.85 | +1.36 ± 3.83 | −0.91 ± 3.56 |
| 2 | +1.41 ± 3.72 | +9.17 ± 3.68 | +4.08 ± 3.17 | +6.91 ± 3.70 |
| 3 | +4.99 ± 3.17 | +7.06 ± 3.46 | +4.84 ± 3.39 | +7.61 ± 3.72 |
| 4 | +4.03 ± 3.28 | +6.15 ± 4.26 | +7.16 ± 3.08 | +7.56 ± 3.65 |
| 5 | +0.96 ± 3.15 | +5.44 ± 4.05 | +2.37 ± 3.58 | +5.09 ± 3.63 |

Indices use permutations in input order of Roll / Beam / Platform and Bow / Mjolnir / Drill. Many correlated comparisons, 992 games per policy per cell. Every Brawl kit and both rivals showed a negative student and joint point difference vs ordinary. Brawl W/L/D was 1348/619/17 for student, 1350/622/12 for joint and 1465/505/14 for ordinary. Student minus founder on Brawl was −2.37 ± 2.71 and joint minus founder −2.39 ± 2.58. Unrelated was within tolerance for both. Explicitly test Brawl practice while retaining an untouched random evaluation.

## Reproduction

Release 0f168816, 2026-12-13 23:55:27 to Dec 14 01:09:07 ET. Invocation `3b7c73524e614061b8f0148d92850649`. Both CPU verifiers and an independent raw reconstruction agreed on all 504 batches, nine parity records and 1,876 paired differences and widths. From the repo root in the artifact venv with CUDA hidden, TF32 disabled and no inherited BOPL settings, use the following commands.

```sh
d=train/research/kit_cycle
C=f315515dd4ac22898039460f55f4a0c2eb33333c199df3b22b563b1ad9811407
P=783add8d34787b38bb103dbd538f9dbaa0a19f68e06022007d36ac9220341941
R=32183354dd9481d4777f1c1cb4f1572dc6c8b30dce9d4737477c3a0b0f10cd7b
python -B "$d/kc09.py" verify "$C" "$P" "$R"
python -B "$d/check_kc09.py" "$P" "$R"
```

Score SHA-256 `c183ff83d73b0746182960eb101d89c3a2397c7e14b03d77502581a51e89ce5c`.

## When games ended

The [post hoc split](kc09_phases.json) recomputed from [all raw games](kc09_phases.py) agreed with a separate analyst's timing counts. Each phase gets 50 × (wins − losses) divided by all starts for that family. Differences sum to the full score gap, and widths reflect the 124 paired maps. These numbers describe when games ended. They cannot tell when the decisive input occurred.

| Student minus ordinary | Through 600 | 601–6,959 | From 6,960 |
|---|---:|---:|---:|
| Roll | +0.60 ± 1.01 | +2.43 ± 1.15 | −0.40 ± 0.68 |
| Bow | +4.51 ± 1.13 | +0.82 ± 1.32 | +0.88 ± 0.46 |
| Other | −0.28 ± 0.85 | +0.20 ± 1.35 | +0.01 ± 1.05 |
| Brawl | −3.78 ± 1.77 | −1.97 ± 2.14 | −0.08 ± 0.58 |

Brawl lost 116 early wins (712 vs 828) and added 34 early losses (267 vs 233), with eight early draws each. That leaves 997 games still playing for the student and 915 for ordinary. Reduced early wins explain most of the opening gap. Compare opening conversions on fresh games after rehearsal, including kit rotations. The favorable Bow opening effect also appears in the [separate opening diagnostic](KB04_RESULTS.md) against different rivals.
