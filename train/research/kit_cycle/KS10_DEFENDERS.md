# KS10 proposal · Replace repeated matchups against the other target's counter

**Assignment design only.** No training release, reservation, selection or strength result. [KC16](KC16_TRANSFER_RESULTS.md) found that higher rates gained mainly against the two recorded counters. [KS08](KC15_RESULTS.md) changed the pairing of existing defenders and Roll rotations without improving random Roll performance. This proposal changes which defenders the bot plays.

## What the existing policy practiced

Each of 12 target orders has 16 practice rows. Two face that target's recorded counter, two face the other target's counter, and 12 face random defenders. In fresh target games the [assignment](kc10.py#L36) includes the target's own counter and random defenders drawn outside all 290 excluded multisets. The other recorded counter never appears there.

The [KS09 exposure recount](ks10_defenders.json) uses the original training witnesses. Game totals include reconstructed boundaries and do not measure decision shares.

| Policy | Roll against Bow counter | Bow against Roll counter | Total directly witnessed | Total reconstructed only | All completed games |
|---|---:|---:|---:|---:|---:|
| Higher rates | 55,209 | 55,786 | 104,029 | 6,966 | 1,185,937 |
| Original rates | 53,529 | 54,147 | 100,838 | 6,838 | 1,150,481 |

These repeats can still teach useful skills. Removing them could also harm performance against those two combinations. Any test should measure that risk explicitly.

## Proposed matched test

Preserve the original rates, seed matching between arms, founder, fixed opponent policies, every learner row, 64 rehearsal rows, own-counter practice, training budget and single native actor. Replace just the other counter's two rows per target order by previously excluded defenders. The 96 candidate triples come from the KS03 joint table after excluding all existing KS09 defender multisets. Preserve the original order within each triple. Sort by SHA-256 of the compact JSON array containing the string KS10 and the ordered triple, followed by a newline. Assign the first 24 without replacement in ascending row index. The candidate now practices 84 random defenders per target. Distinct defender multisets across all rows rise from 194 to 218 within the unchanged 290 exclusions.

Train a matched ordinary control with the new defender column and a same-seed original mixed control with the old column. Before any launch freeze the complete training protocol, check configs, independently verify and register the release. Test the change on both targets' fresh random opponents against the original mixed control with rival-specific checks. Include a separate diagnostic against the displaced matchups. Preserve the full direct, founder midpoint, other-kit and rotation checks. Keep all groups separate from confirmation. No claim about why performance changes.

Run [ks10_defenders.py](ks10_defenders.py) with the artifact Python on CPU. All three tests passed. Independent reconstruction regenerated the defenders, assignments, hashes, counts and full report. SHA-256 `a430d467c39d70610eea7cdae37156c609e55692a4856379e04cd79a940196da`.
