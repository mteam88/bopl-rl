# KQ03 · one two-kit teacher clears both gates

**Training one policy on both film kits gained 4.91 ± 1.15 percentage points over ordinary broad training on those kits.** With equal total learner decisions it also beat the two separate specialists playing their own kits. The primary contrast, specialists minus joint, was −1.39 ± 1.00 pp. With every finish from tick 6,960 scored as a draw it was −1.20 ± 0.95. Neither the old student KC05 nor a weight merge played here. Test both before deciding whether the new actor is better.

[Design](KQ03.md) · [Teacher gates](LONG.md) · [Training exposure](LONG_RESULTS.md) · [All cells](kq03_score.json) · [Timing, slots and button use](kq03_effects.json) · [Equal-weight comparisons](kq03_signal.json)

## Scores

Each target has 5,952 games per approach, with 496 starts, six slot orders and both seats. The unrelated set has 1,984 games each for four actors. Total 67,456 games from 1,984 worlds on 124 maps. Scores are wins plus half draws divided by games. Widths are 1.96 paired standard errors across maps. They exclude training variance, model selection and uncertainty about new opponents. One training seed, two fixed opponents, both actors reacting, D0 repeat four throughout. Only simulator evidence.

| Actor | Target W/L/D | Target score | Late as draw | Roll | Bow | Unrelated W/L/D | Unrelated score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Founder | 7743/3972/189 | 65.84% | 65.24% | 69.80% | 61.88% | 1114/826/44 | 57.26% |
| Ordinary | 8052/3692/160 | 68.31% | 67.15% | 72.76% | 63.87% | 1156/796/32 | 59.07% |
| Joint | 8658/3129/117 | 73.22% | 72.08% | 77.36% | 69.09% | 1156/798/30 | 59.02% |
| Tilted | 8611/3176/117 | 72.83% | 71.37% | 77.09% | 68.57% | 1142/811/31 | 58.34% |
| Separate specialists | 8496/3299/109 | 71.83% | 70.88% | 75.22% | 68.44% | — | — |

The specialists lost 166 points to joint. Roll accounted for −2.14 ± 1.31 pp and Bow −0.65 ± 1.49. The prespecified secondary, tilted minus joint, was −0.39 ± 0.97 overall, −0.27 ± 1.20 on Roll and −0.52 ± 1.40 on Bow. Late-as-draw gave −0.71 ± 0.89, −0.84 ± 1.08 and −0.58 ± 1.36 respectively. No clear improvement from reallocating starts. Joint spent more decisions on Roll than its separate specialist. The training recipes differ in more than knowledge sharing.

## Why joint qualifies

Joint had the highest raw score in both families. The two separate specialists are a diagnostic pair only. These are joint's gains in points. Every column after ordinary compares to founder.

| Family | vs ordinary | vs founder | DC01 | R2 | Seat 0 | Seat 1 | Random | Counter | Late as draw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Roll | +4.60 ± 1.47 | +7.56 ± 1.62 | +10.16 | +4.96 | +6.65 | +8.47 | +6.78 | +9.91 | +6.99 |
| Bow | +5.22 ± 1.74 | +7.21 ± 1.76 | +10.52 | +3.90 | +8.37 | +6.05 | +6.45 | +9.48 | +6.69 |

Against ordinary, Roll gained +6.92 ± 2.46 on DC01 and +2.28 ± 1.82 on R2. Bow gained +6.12 ± 2.43 and +4.32 ± 2.21. On recorded counters Bow gained +10.25 ± 3.08, compared with +3.54 ± 2.02 on random opponents. Roll gained +4.87 ± 2.80 and +4.51 ± 1.76 respectively. Each family has 1,488 counter games and 4,464 random games per actor. All 96 random training defender triples had only one order per family in joint training. Both recorded counters had all six. Random evaluation opponents exclude those training multisets.

| Family and metric | Recorded | Order 1 | Order 2 | Order 3 | Order 4 | Order 5 |
|---|---:|---:|---:|---:|---:|---:|
| Roll score, % | 78.38 | 76.66 | 78.73 | 76.76 | 76.41 | 77.22 |
| Roll vs founder, pp | +8.82 | +7.81 | +7.46 | +6.96 | +8.27 | +6.05 |
| Roll vs ordinary, pp | +4.59 | +6.10 | +6.40 | +3.28 | +5.80 | +1.46 |
| Bow score, % | 68.80 | 68.45 | 69.86 | 70.26 | 68.60 | 68.55 |
| Bow vs founder, pp | +11.29 | +9.68 | +8.87 | +6.30 | +6.75 | +0.35 |
| Bow vs ordinary, pp | +7.36 | +4.13 | +8.27 | +5.09 | +3.48 | +2.97 |

Orders follow permutations of the recorded triple, 992 games each. All 12 point estimates beat both baselines, but Bow in reverse order gained only +0.35 ± 3.44 against founder. Comparing the five reordered scores with the original on the same worlds, then subtracting the founder's corresponding change, gave Roll −6.43 ± 5.62 on DC01 and +3.41 ± 4.33 on R2. Bow gave −6.49 ± 6.10 and −3.31 ± 4.97. Relative to ordinary these were −2.94 ± 5.65 and +2.98 ± 3.93 on Roll, −1.73 ± 4.74 and −3.41 ± 5.26 on Bow. The relative decline on Bow partly reflects the founder's strong reversed order. Rival blocks use different starts.

## Where to look on film

Bow's net gain over ordinary was concentrated in finishes by tick 600, contributing +4.20 ± 1.10 pp of +5.22. Joint had 1,972 early wins and 749 early losses vs ordinary's 1,444 and 721. Middle and late finishes contributed +0.70 ± 1.24 and +0.32 ± 0.53. Roll split its gain across early (+2.16 ± 1.00), middle (+2.80 ± 1.25) and late (−0.35 ± 0.90). All games stay in the denominator. Finishing early does not identify the action that won. Next inspect the first successful ability use and opponent response for Bow, including early losses. Button use alone cannot establish a cast. For example joint held the Bow input on 6.27%, 6.97% and 6.70% of decisions on average by game across slots, including locked holds.

## Is consolidation worthwhile?

On unrelated triples joint was −0.05 ± 2.64 pp versus ordinary. This leaves a meaningful regression possible. An exploratory equal average across Roll, Bow and unrelated gives joint **+3.26 ± 1.20** versus ordinary, +4.09 ± 1.66 against DC01 and +2.42 ± 1.54 against R2. Recoding late finishes gives +3.09 ± 0.89 overall. [Computation](kq03_signal.py) preserves within-map dependence across families.

KC08's planned teachers use joint on both targets and founder elsewhere. That routed comparison gives +2.67 ± 1.11 versus ordinary and −0.59 ± 0.88 versus joint itself. It falls short of the eventual three-point target on this screen. These selected scores do not bound what a student could learn. Keep the prospective transfer test as a direct check of what survives the merge and rehearsal. Treat unmodified joint as a serious single-actor candidate in its own right. Compare both with the exact half-founder blend, ordinary and KC05 on fresh pairs, including Brawl retention and two other rivals. Require independent confirmation. No promotion.

## Verification

Dec 13 2026, 23:06:34–23:46:38 ET, bopl-kq03, invocation `a35ff46edf094d788b2482868f40bade`. 272/272 batches. Eight device parity pilots of 31,744 rows each reported zero maximum error. Both CPU reconstructions and separate raw review agreed on all 32 groups, parity and nominations. Independent arithmetic also matched the donor comparison. They checked stored outcomes without replaying those games. KQ02 remains sealed.

```sh
d=train/research/kit_cycle
T=e763bac2618933932c7c30cfbf70471d324e8a305040ab47381ca2afe6b93e50
P=9dc835593e6d34ef107e4535f2bf9b2de86010c9a7110ce0f68d91910e7f3a75
R=d0af1dc1402097beb8e545810bbf5a483d506027215305552e14aedfbd2ad061
python -B "$d/kq03.py" verify "$T" "$P" "$R"
python -B "$d/check_kq03.py" "$P" "$R" | cmp - "$d/kq03_effects.json"
python -B "$d/kq03_signal.py" "$R" | cmp - "$d/kq03_signal.json"
```

Use the artifact venv, CUDA hidden, TF32 disabled, one CPU thread, no inherited BOPL settings. The score digest is `124734252f317934d6c13f53aff7711217cb885566421ae6046a9817a3951476`.
