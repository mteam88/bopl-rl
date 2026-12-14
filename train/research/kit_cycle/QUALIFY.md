# KQ01 · compare the two specialists with shared training

Prospective screen for the [KS03](ORDERS.md) actors. Release only after complete training, external seal, CPU verification, exposure review, fresh checks and a separate evaluation decision. No real player or commercial service. This screen nominates teachers only.

Each film kit gets all six permutations on each of 124 maps, one seat-swapped pair per order. Three blocks vs the frozen BR01 founder and three vs K2, with order assignments balanced over maps. These are 1,488 games per pilot per family. The pilots are founder, ordinary, joint and the corresponding specialist. Separately evaluate the three shared policies on unrelated triples. Every pilot in each cell gets the same game, seats, seed and rival. Each map sees each order once across both rivals. Order is therefore confounded with opponent within map. In each target block the family's recorded counter takes 31 pairs, with 93 random opposing triples excluding all KS03 training defender multisets. Compare the random and counter cases separately. For unrelated triples exclude the two learner multisets, and exclude training defender multisets from the opposing side. Uniform concrete power-ups with replacement subject to exclusions. Training maps are included. FP32, both sides zero delay, repeat four, 240 warmup, 10,800 cap. 66 batches, 16,368 games. No retries or partial scores.

Primary comparison is the two specialists on their own kits minus joint, equal family and map weights. Report per-family differences against joint, founder and ordinary, the six orders, each rival, counter and noncounter, and the shared actors' broad results. Score wins plus half draws and show late-as-draw. Use map clusters for descriptive 1.96 SE half-widths. Single training draw. Comparing two specialists is diagnostic and cannot stand in for a consolidated actor.

A specialist qualifies for consolidation review on its kit if it has a positive lower bound vs founder, positive point gains vs ordinary and joint, and positive gains vs founder on both rivals and on random opposing kits. Prefer joint for a family when it matches or beats the specialist and clears the same founder, rival, random and ordinary checks. Otherwise hold out the family. Review negative orders and late losses before consolidation. No inferred deployment, recipe superiority or new best. Use independent fresh games for any later single actor, with both direct weight averaging and ordinary continuation as controls.

## Local handoff

The schedule-only digest is `9dd4949baed7f58c64125c20be79efde35422894391260d72b1733271570175c`. Synthetic tests check all 2,232 seat pairs, order coverage, training-defender exclusions, the sign and pairing errors. These checks give no performance evidence. After KS03 exits successfully, record the digest of its complete.json separately as T. From the repository root use the local artifact venv with CUDA hidden, one CPU thread, TF32 off and no inherited BOPL settings.

```sh
d=train/research/kit_cycle
python -B "$d/orders.py" verify 0f5f4b03622b43392df60587a741d00db89d046f01f51cf321a3a327d3745187 "$T"
python -B "$d/order_counts.py" ks03 "$T"
python -B "$d/qualify.py" design
python -B "$d/qualify.py" check "$T"
```

The final check prints the evaluation pin P only with all endpoints present. The design digest alone never authorizes dispatch. After separate review and release use the guarded local CUDA 0 service with `qualify.py launch "$T" "$P"`. Seal receipt.json after successful exit as R. Verify on CPU with `qualify.py verify "$T" "$P" "$R"` and independently reconstruct the outcome before any teacher decision.
