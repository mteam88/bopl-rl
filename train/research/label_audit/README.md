# X01 label audit · fixed before reading outcomes

Development-only diagnostic. No simulation or model selection. Use **only after** [X01](../rank_transfer/PLAN.md) completes and passes its own pinned `verify.py`. The audit checks the completion receipt, frozen development digests, input pin, and [development verification](../rank_transfer/verify.py) including the exact train-only refit. It does not open test games or the arm key; it does not replace full verification. No X01 or R02 outcomes used in this design.

**Question 1: is the winner of one noisy six-decision search still better on the other draw?** T picks the first maximum of stream A including raw, scored on B, then reverses roles. Average directions *within root*. Show each direction, same-stream max and its optimism, top-index disagreement and all-flat menus. **Question 2: does the [frozen ridge](../rank_transfer/FIT.md) recover a better choice?** S picks the first maximum including raw without any validation labels. Score on both draws. Use the saved model unchanged; train S is in-sample, never evidence of transfer.

For **each** selector and scoring direction report these paired contrasts, in local discounted-return units:

- `vs_raw`: selected minus raw (exact zero baseline).
- `vs_uniform`: selected minus expected uniform over the three nonraw tuples **on exactly the roots this selector overrides**, zero otherwise.
- `vs_prior`: same but choose the highest masked actor joint log probability among nonraw options (sum the saved three conditional head log probabilities in float64, first tie wins). Not the proposal probability. Neither baseline is X01's P.

A positive raw contrast alone need not reflect ranking skill. Decompose it into `uniform_random_timing` (same override fraction within each game and direction, spread uniformly over eligible roots), `timing` (matched-root uniform minus random timing), and `vs_uniform`. This is an accounting identity on sampled menus, not a causal estimate of trigger quality. The matched baselines inherit any oracle knowledge in T's override mask. T and S choose different roots; their matched effects are not a fraction recovered.

Within each game average over its uniform reservoir and multiply by **eligible decisions / all decisions**. Zero for no eligible decisions. This estimates the mean *single* intervention advantage on a random decision from that raw game, not a sum over overlapping windows. Average both tracks and seats equally per map; then equal maps. Report paired validation map effects, leave-one-map-out range and positive count. As a sensitivity only, enumerate all 256 whole-map sign flips for one-sided positive mean (ties included), Bonferroni ×6 for the six validation contrasts above. This requires independent symmetric map effects under the null, **not** a randomized test: kits cycle across maps, eight maps give weak resolution and sign symmetry is unverified. No go/no-go rule. Training (24 maps) descriptive only. Retained-root counts are unweighted; neither roots, seats nor directions are independent replicates.

**Menu support is not activation.** Count changed ability masks ignoring jump, and strictly cooldown-ready single-slot alternatives, with [slot field 7](../../bopl_rows_v4.h#L642) (`timer > cooldown`, not `>=`). Approximate raw's target as its first requested strictly ready known slot in index order. Split new ready-ID options into raw targeting none versus a *different* ID (exclude duplicate IDs). Count choices and decompose `vs_uniform` into additive contributions on/off the latter menus, never selecting roots by outcomes. A raw chord can already request that alternative. [Cooldown advances, form state, terrain and special checks](../../../native/src/rollout/mod.rs#L12405), clones, releases, aim and duration all matter; these labels don't record actual fork activations. No changed mask does not prove a latch, nor do four tuples imply four firing opportunities.

Both streams reuse the same root, menu, world, predicted opponent model, reward and privileged critic, with separate continuation PRNGs and common random numbers across options within a stream. Cross-scoring isolates fresh continuation noise only; shared model bias can look repeatable. The shadow rival uses the candidate network, not necessarily the real fixture rival. No labels exist for non-triggered roots. This cannot establish whole-match, live, or human strength, or justify retuning X01.

From repo root (tests are synthetic; **audit command only after full X01 verification**):

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=native/artifacts/rl/venv/bin/python D=train/research/label_audit
nice -n15 taskset -c 8 "$P" -B "$D/test_audit.py" -v
# After X01 verification only:
nice -n15 taskset -c 8 "$P" -B "$D/audit.py" native/artifacts/rl/rank_transfer01
```
