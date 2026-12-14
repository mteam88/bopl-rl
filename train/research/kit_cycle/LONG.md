# KS04 · longer specialization and correcting unequal practice

KQ01 qualified neither family. Skip KC07. Roll beat the founder on all six orders but missed its prespecified lower bound. Bow and shared results were noisy. Try a fresh training seed with materially more learning time, retain the unmodified equal-start joint arm, and test whether reallocating starts improves Bow without losing Roll. No conclusion about training length alone across studies.

Train all five from BR01 27579 with new optimizer and fixed founding opponent, using the inherited D0 both seats, repeat four, 111 maps, FP32 trainer and 245,760,000-decision schedule. Seed 127813, same in every arm, distinct upper 24 bits from KS01–03. Reuse the exact KS03 defender column and four tables, so training lineups are deliberately familiar. No KS03 weights are continued. The new arm changes only learner assignments in the joint table. Compare equal total learner decisions for split, joint, tilted and ordinary. Only the final endpoint of each job is eligible.

| Job | Updates | Learner decisions |
|---|---:|---:|
| Roll | 5,000 | 122,880,000 |
| Bow | 5,000 | 122,880,000 |
| Joint, equal starts | 10,000 | 245,760,000 |
| Tilted, 102 Roll and 154 Bow rows | 10,000 | 245,760,000 |
| Ordinary broad | 10,000 | 245,760,000 |

For tilted replace 26 joint Roll rows with the corresponding Bow learner, preserving each row's defender. Leave exactly 17 of each Roll order. Replace one counter row per order, three of each recorded counter overall, and select the rest from non-counter rows by deterministic shuffle. The Bow orders then have 25 or 27 rows. The new arm changes the conditional defender mix. In particular 20 random Roll matchups disappear, so do not attribute a difference to decision balance alone. The 40/60 target comes from the midpoint of the [KS03 Roll decision bounds](ORDERS_RESULTS.md) under equal starts. Verify bounds again. No guarantee of equal exposure.

Single guarded local training reservation, 983,040,000 decisions total. Five-hour outer cap, inherited two hours per worker, 120 s desktop grace between jobs, no restart, partial selection, cloud or live use. Require a clean exit, external seal, both CPU audits of counts, exposure and endpoints, and separate review before any evaluation. Leave interrupted reservations sealed. No change to FM01.

## Next decision

Use a new independent screen with both rivals outside KQ01 (DC01 broad 12881 and R2). Cross all six orders with each rival within map using identical worlds across orders, both seats, all 124 maps. Include fresh opponent kits excluding training defender multisets, with recorded counters in a separate quarter of target pairs. Report separate seat, order, rival, random, counter and late-as-draw results. Also test the shared policies on unrelated kits. Cluster at map level for 1.96 SE half-widths, single training seed. The primary contrast remains the two specialists on their families versus equal-start joint, weighted equally. Prespecified secondary is tilted minus joint overall and by family.

For consolidation review pick the highest scoring of the specialist, joint and tilted per family (ties prefer joint, then tilted). Require a positive paired lower bound versus founder, at least +3 points versus ordinary, gains versus founder on each rival, each seat, random defenders and late-as-draw, and no order below founder by more than five points. Otherwise hold out that family. These are development screens with selection, never confirmation. Separate early vs late effects and check retention. Evaluate any subsequent single student on independent starts against its exact cheap blend, KC05, ordinary, joint, tilted and founder before any repeat. Do not override decisions on the strength of one rescue.
