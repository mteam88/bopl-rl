# KC11 · Two-kit practice beat ordinary training, but the cheap merge stayed close

The shared bot scored **70.15%**, gaining **3.91 ± 0.97 percentage points** over ordinary training at the same budget and **6.41 ± 0.97** over KC05. It gained **2.11 ± 0.77** over the midpoint of its weights and the founder's. This missed the three-point threshold, the only failed direct gate. Neither specialist qualified as a teacher. Skip split transfer and keep the live policy unchanged.

[Design](KC11.md) · [KS06 training](SCALE_RESULTS.md) · [All 101 groups](kc11_score.json) · [Timing and slots](kc11_slots.json) · [Teacher combinations](kc11_teachers.json) · [Exploratory Bow contrast](kc11_bow_order.json)

## What one bot achieved

Each actor played 27,776 games on the same 3,968 worlds. Roll / Beam / Platform and Bow / Mjolnir / Drill each have 5,952 games covering all six permutations. Other kits have 3,968. Overall gives those three families equal weight, draws half credit. Raw W/L/D below total 15,872 per actor. Brawl is separate with 1,984 games per order and 11,904 across orders. Scores are percentages.

| Actor | Roll | Bow | Other | Overall | W / L / D | Original Brawl | All Brawl |
|---|---:|---:|---:|---:|---|---:|---:|
| KS06 mixed | 78.49 | 71.48 | 60.47 | 70.15 | 11232 / 4452 / 188 | 80.47 | 78.67 |
| Ordinary | 72.51 | 64.49 | 61.71 | 66.23 | 10489 / 5156 / 227 | 76.41 | 76.50 |
| Founder + mixed midpoint | 76.39 | 68.77 | 58.97 | 68.04 | 10877 / 4790 / 205 | 77.47 | 75.86 |
| Roll + Bow midpoint | 75.66 | 68.09 | 60.14 | 67.96 | 10829 / 4817 / 226 | 78.12 | 76.21 |
| KS05 mixed | 76.45 | 67.32 | 59.79 | 67.86 | 10828 / 4840 / 204 | 75.88 | 75.99 |
| KC08 student | 75.28 | 67.75 | 58.54 | 67.19 | 10727 / 4927 / 218 | 72.98 | 71.03 |
| KC05 | 70.00 | 62.64 | 58.57 | 63.74 | 10078 / 5512 / 282 | 77.70 | 74.20 |
| Founder | 71.52 | 61.86 | 58.88 | 64.09 | 10134 / 5455 / 283 | 73.77 | 72.19 |
| Roll specialist | 78.16 | 61.31 | 60.50 | 66.65 | 10599 / 5068 / 205 | 76.44 | 74.73 |
| Bow specialist | 72.19 | 70.54 | 59.69 | 67.47 | 10744 / 4888 / 240 | 75.18 | 75.16 |

| Mixed minus | Overall | DC01 broad 12881 | R2 | Late finishes as draws |
|---|---:|---:|---:|---:|
| Ordinary | +3.91 ± 0.97 | +6.40 ± 1.62 | +1.43 ± 1.22 | +3.75 ± 0.79 |
| Founder + mixed midpoint | +2.11 ± 0.77 | +3.98 ± 1.23 | +0.23 ± 1.14 | +1.88 ± 0.66 |
| Roll + Bow midpoint | +2.19 ± 0.89 | +3.65 ± 1.35 | +0.73 ± 1.14 | +1.90 ± 0.79 |
| KS05 mixed | +2.29 ± 0.94 | +4.20 ± 1.47 | +0.39 ± 1.12 | +2.08 ± 0.79 |
| KC08 student | +2.96 ± 0.79 | +4.87 ± 1.29 | +1.05 ± 1.17 | +2.68 ± 0.70 |
| KC05 | +6.41 ± 0.97 | +8.85 ± 1.46 | +3.97 ± 1.36 | +5.53 ± 0.84 |

Against ordinary, mixed gained +5.99 ± 1.59 on Roll and +6.99 ± 1.62 on Bow. Other kits lost 1.23 ± 1.61, within the two-point retention rule by point estimate, though larger losses remain plausible. Original Brawl gained +4.06 ± 2.32, all Brawl +2.16 ± 1.00. Finishes through tick 600 accounted for +2.34 ± 0.60 of the overall gain against ordinary.

## The teaching decision

The primary estimate for two specialists playing their own kits versus mixed was **−0.64 ± 0.92** across 11,904 games per approach. It was −0.45 ± 0.82 with finishes from 6,960 recoded as draws. Both specialists cleared the ordinary and founder requirements. Both missed the mixed margin, lower bound and positive score on each rival.

| Specialist on its target | vs ordinary | vs mixed | vs mixed on DC | vs mixed on R2 |
|---|---:|---:|---:|---:|
| Roll | +5.65 ± 1.58 | −0.34 ± 1.36 | −0.82 ± 2.27 | +0.15 ± 1.63 |
| Bow | +6.05 ± 1.70 | −0.94 ± 1.40 | −3.70 ± 1.94 | +1.81 ± 1.90 |

The [prespecified assignment check](KC11_TEACHERS.md) used ordinary for unrelated kits. Using mixed for both targets produced +0.41 ± 0.54 overall versus pure mixed, all from changing the unrelated policy. Substituting the Roll specialist alone gave +0.30 ± 0.67, Bow alone +0.10 ± 0.69 and both −0.01 ± 0.76. These are arithmetic combinations of complete games by different actors. No student was trained. Training costs were matched in aggregate. The specialists had separate optimization, different defender coverage and different realized practice.

## Where to test next

The left rotation cost mixed 5.57 ± 2.45 points on Brawl. Finishes by tick 600 accounted for 5.54 ± 1.91. With Dash held in the middle, reversing the other two slots cost 4.74 ± 2.37 for mixed and 6.22 ± 2.69 for ordinary. Average Dash first versus last was −2.58 ± 1.67 for mixed. Keep the non-Dash order in the [controlled opening comparison](KB08_RESULTS.md). Rotation changes observations and the priority of simultaneous inputs.

**Exploratory after seeing the six Bow orders.** Mixed beat its founder midpoint by +5.83 ± 2.01 when Bow preceded Drill, versus −0.40 ± 1.81 when Drill came earlier. The paired difference was +6.23 ± 2.74 across 2,976 games per half per actor, +6.79 ± 3.94 on DC and +5.68 ± 4.02 on R2. Mixed itself changed +1.76 ± 1.84 and the midpoint −4.47 ± 2.33. Much of the difference comes from the comparison actor. Test extra practice on the latter orders against unchanged mixed training and repeat this contrast on fresh starts.

Widths are 1.96 paired standard errors across 124 maps. Both players reacted with one native policy each, D0 repeat four, FP32, temperature one. One training seed and two familiar simulated rivals with different starts. No estimate of training variance, human performance or independent confirmation.

## Verification

Release fe59f46c, bopl-kc11 invocation `3b41d2ab072a40f8a65808643901856c`, Dec 14 2026 07:12:22–09:52:34 ET. Both CPU checks and independent raw reconstruction agreed on 1,120 batches, 12 parity records, 277,760 games and the decisions. A separate raw review checked all Brawl contrasts. No reruns. Use the artifact venv from root with CUDA hidden, TF32 disabled, one thread and no inherited BOPL variables.

```sh
d=train/research/kit_cycle
T=8dd45b94442f0e868d84f956dd3099a18a16557411b623a9c556f0f9c10b1149
P=55b4234e2306c94060407d9f320acc1690e7774220dd9f6b85c1432ad715c1a4
R=fd711c52d452279e9ef5f64159d5e98af13a74bdc4186a7f87c69d30fce35bee
S=e0c810ee98f9bf549098dd7567d7e9e66040169bc96cf65368acf8e31168cf5b
python -B "$d/kc11.py" verify "$T" "$P" "$R"
python -B "$d/check_kc11.py" "$T" "$P" "$R"
python -B "$d/kc11_slots.py" "$T" "$P" "$R" "$S"
python -B "$d/kc11_teachers.py" "$T" "$P" "$R" "$S"
python -B "$d/kc11_bow_order.py" "$T" "$P" "$R" "$S"
```
