# KB04 · The student starts just as often, with a different first ability

By tick 300 the student had activated an ability on 2,256 of 2,976 starts and the joint teacher on 2,255. The student opened with Bow 116 more times and Drill 115 fewer times. It fired 167 more arrows by tick 600 but recorded four fewer lethal hits. The early score difference between them remains uncertain.

[Design](KB04.md) · [All 23 groups](kb04_report.json) · [Collection clock test](CLOCK.md)

## Actual activations

All 2,976 starts per actor count, including early losses and games with no activation. First ability comes from a live controller and a four-tick activation window. Every first activation was on a pressed slot with the assigned controller IDs. Two ordinary windows had more than one slot activate, with unknown order. Multi-button inputs include held buttons.

| Actor | Bow / Drill / Mjolnir first by 300 | Multiple / none | By 600, Bow / Drill / Mjolnir first | Multiple / none | Arrows / lethal hits |
|---|---:|---:|---:|---:|---:|
| Ordinary | 1102 / 711 / 122 | 2 / 1039 | 1320 / 976 / 407 | 2 / 271 | 2287 / 107 |
| Joint | 1200 / 953 / 102 | 0 / 721 | 1357 / 1137 / 283 | 0 / 199 | 2371 / 94 |
| Student | 1316 / 838 / 102 | 0 / 720 | 1441 / 1033 / 306 | 0 / 196 | 2538 / 90 |

Student minus joint at tick 300 was +3.90 ± 1.48 percentage points for Bow first and −3.86 ± 1.42 for Drill first. Already at tick 120 the student had 170 Bow activations versus 118 for joint and 186 for ordinary. Neither other ability had activated first yet. By tick 600, 2,751 of the student's 2,780 first activations and 2,758 of the teacher's 2,777 involved multiple ability buttons. When at least two pressed slots were timer-ready before that decision, the lowest such slot activated in 1,816/1,825 and 1,865/1,872 cases respectively. Timers may change during a decision. These counts alone cannot identify which action would win.

## Early score contribution

| Actor | W / L / D through 600 | Still playing | Contribution | Difference from ordinary |
|---|---:|---:|---:|---:|
| Ordinary | 712 / 331 / 25 | 1,908 | +6.40 pp | — |
| Joint | 967 / 388 / 13 | 1,608 | +9.73 pp | +3.33 ± 1.64 pp |
| Student | 927 / 374 / 12 | 1,663 | +9.29 pp | +2.89 ± 1.66 pp |

Joint gained more early wins and suffered more early losses. Its advantage against DC01 broad 12881 was +6.01 ± 2.06 pp, against R2 +0.64 ± 2.38. Student minus joint pooled was −0.44 ± 1.61 pp. Contribution is half the difference between win and loss rates over all starts. Ongoing games remain unscored beyond tick 600. All estimates use paired map differences with 1.96 standard errors across 124 maps. The 248 worlds cross both seats and six orders with three actors for 8,928 openings. One training draw, two fixed rivals on different worlds, many comparisons. No final strength or human inference.

## Verification

Release ded22efd. Dec 14 2026 00:45:27–00:53:10 ET, invocation `328d2ee29e2f47f18f6cfe9354f3f5ea`. KB04 plan pin `de127e22b071803d4bd5a901640b4231fe7e4ff1c4bd51ab9d59e63afc1fa44a`. External complete.json seal `a5f78fc7b985a62c7a5a46978a13880d85e8016f18410db2aab02cf69805cbab`. Report SHA-256 `25fdb7f3ba62a2c7fb8e7775d3935712f0d2786c89a0a6dca7e8285db2d9f07e`. CPU replay of both recorded inputs matched all 36 tapes. The separate verifier and independent raw review reproduced the report and five parity records.

## Post hoc follow-through

[Reconstruction](kb04_follow.py) · [Paired order interactions and second activations](kb04_follow.json)

By tick 300 the student activated Drill second after Bow 740 times versus 665 for the teacher and 489 for ordinary. Counting any Drill by 300 reduces the student deficit from 115 openings to 39 (1,579 versus 1,618, −1.31 ± 1.93 points). By 600 the difference is −0.97 ± 1.69. In the 263 matched openings switching first Bow and Drill between student and joint by 300, the net contribution to the early gap across all starts was 0.00 ± 0.57 points.

With Drill earlier than Bow in the kit, joint gained 15.46 ± 3.23 points in Drill-first frequency by 300 over ordinary. In the reverse order it gained 0.81 ± 2.14. The corresponding difference in early score gains between those order groups was just +0.40 ± 2.67 points. This weakens the case for forcing Drill first. Histories also changed between actors and these splits cannot establish causation. Preserve follow-through when testing changes.
