# KC14 secondary analysis · Which opponents saw a change in practice?

Freeze before launch. The [KS08 training change](KS08_RESULTS.md) added 45 combinations of learner order and opposing ability ID and removed 10. Test whether the coverage minus mixed score difference is larger in rotations that encountered newly covered IDs. No new games, changes to the [registered tests](KC14.md) or nomination decisions.

For each Roll order, form the sets of opposing ability IDs present in mixed and coverage's 12 random training rows each. Exclude both fixed counter triples. An ID in coverage alone is added. An ID in mixed alone is lost. Use set membership irrespective of duplicates or opposing slot. These labels refer to this specific practice table. They do not describe what the founder knew.

Partition each of the 4,464 random Roll starts by whether the opposing triple contains any added ID and any lost ID for that order. Count both seats. The counts below were independently reproduced from assignments before launch.

| Starts per actor | Added only | Lost only | Both | Neither |
|---|---:|---:|---:|---:|
| DC | 1,014 | 190 | 114 | 914 |
| K2 | 970 | 182 | 106 | 974 |
| Total | 1,984 | 372 | 220 | 1,888 |

Report coverage minus mixed in each group overall and per rival, plus each group's contribution divided by all random starts of that panel. Verify that contributions reconstruct the official difference. Use W/D/L scores 1, 0.5, 0. For each group use the ratio of totals with the map residual formula from KC14. Include maps with zero group starts.

For the focused comparison use the 355 of 372 random worlds with both added-only and neither rotations. Within each world, average coverage minus mixed over both seats and all rotations in each of these two groups separately. Subtract neither from added-only and average the paired differences equally across eligible worlds. Report pooled and by rival, with counts. Use 1.96 standard errors over the 124 map clusters, using eligible world counts in the ratio. Do not treat rotations or seats as independent. Rotation, opponents and other changes to training may account for any pattern. This cannot isolate an individual ability's effect.

Use the verified KS08 seal and KC14 plan in STATUS. Run only after clean closure, both registered verifiers, phase reconstruction and separate raw review. Require receipt and score digests, reconstruct from validated batches on CPU and check denominators. Keep the evaluation sealed until then.
