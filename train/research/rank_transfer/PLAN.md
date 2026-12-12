# X01 · Can one actor row recover the diverse-menu gain?

**Prospective development screen, 2026-12-12.** [Audited R01](../rank_audit/README.md) gained 9.17 score points over raw, but both the trigger and the ranking used information unavailable live. Test a frozen 142B generalist plus a tiny decision rule, not another oracle replication or an actor retrain. Use independent development fixtures only; leave R02 and human holdouts sealed.

## Why include a cheap prior?

In the [old pilot](../rank_retest/pilot.json), sum terminal win minus loss over two 32-decision retest streams per root (unresolved = 0). Compare raw `tested[4]`, uniform expectation over `tested[4:8]`, and the diverse ranker's `tested[chosen[1]]`:

|Retrospective sample (32 games)|Roots × streams|Raw|Uniform|Ranked|
|---|---:|---:|---:|---:|
|Losing windows|145 × 2|−217|−201|−176|
|Matched winning windows|145 × 2|204|153.25|202|
|Uniform roots|128 × 2|3|−6.25|6|

Blanket randomization looks costly. This **doesn't test** whether a prospective danger trigger plus random alternatives suffices. These are correlated short-horizon counts, not match scores.

## Remove the oracle twice

1. **Trigger.** The EMA already has a belief auxiliary. In a private [CPU decoder](../../bopl_v4_eval.h), replace the critic's 48 truth inputs with `belief_b2 @ ReLU(belief_b1 @ y)` from the same post-FFN actor vector, then use the original 21-bin expectation and fixed R01 threshold `V̂ ≤ −0.10971687138080596`. Check against [Torch](../../../eval/policy_v4.py); ~72k extra MACs over the critic, no extra recurrent step. Check finite/nonconstant predictions and report true-trigger precision/recall offline only. Calibration after switching D9-trained weights to D0 is unknown.
2. **Choice.** Port the exact [D menu](../rank_next/DESIGN.md) into a pure single-row [helper](MENU.md) for evaluation, not `Gate` (requires world and shadow rows). Keep the native raw sample, conditional jump and button-conditioned aim, legal masks, holds, distinctness and tie order. Use separate policy-local random streams, never world RNG. One state advance and three raw draws even on overrides; respect forced actions. No rollout, privileged field, rival row, rival state or actual rival action at inference.

## Minimal development fit

R01 logs lack candidate labels. Generate 128 fresh raw games at D0, both tracks and seats per map, 24 training maps and eight validation maps. Uniformly sample up to 128 proxy-triggered roots per game by reservoir, replay to label; no terminal-window selection. Save `y`, own kit/readiness, raw and menu tuples, conditional log probabilities and each **paired six-decision return minus raw** via [gate.py](../rank_next/gate.py). Use two independent continuation streams; train on their mean, reserve validation maps entirely. Games with no eligible roots still count in evaluation.

- **R:** unchanged raw.
- **S:** fixed ridge (`mean squared error + 0.01 ‖w‖²`, train-standardized features), predict each alternative's advantage. Use candidate-minus-raw differences of button bits, selected ability IDs, aim unit vector and hold one-hot, plus button-bit differences crossed with `y`. Raw scores zero; first maximum wins. No base probability multiplier that suppresses rare singles.
- **P:** same trigger and menu, uniformly choose a nonraw alternative with probability equal to S's aggregate train override fraction among retained eligible roots (after the per-game cap), otherwise raw. Report realized rates; do not rematch on test.

Check validation paired gains, not teacher agreement. This tests [cost-sensitive imitation](https://arxiv.org/abs/1406.5979) under [asymmetric information](https://arxiv.org/abs/2012.15566); hidden-state advantages may be unlearnable. Abort for leakage, invalid parity or zero eligible validation roots, not weak results.

## Decision

Freeze hashes, fixture and policy seeds and code before scoring. Use [R01 pairing, blinding and scoring](../rank_next/PROTOCOL.md) on fresh worlds: 124 maps × two tracks × both seats × R/P/S = 1,488 full games. Simultaneous Bonferroni 98.33% paired whole-map bootstrap intervals for S−R, P−R, S−P (30k resamples, seed 81384999). Advance an arm to independent confirmation only if versus raw its lower bound exceeds zero, estimate ≥4.5 pp, both tracks and 6,960-tick draw rescore positive, timeout rate up ≤1 pp. P competitive only if it passes and S−P upper bound <3 pp. Null is not parity; this screen is underpowered for small effects. If neither passes, don't scale labels by default.

One spare nice-15 CPU after queued work, no GPU/cloud. [Old timings](../rank_next/DESIGN.md) suggest ~28 CPU minutes for matches plus ~12 for labels/replay before overhead; preflight and cap at 90 CPU minutes, no partial scoring. Perturb truth and rival buffers with actor inputs fixed; demand identical decisions and recurrent bytes. Verify [visibility](../visibility/README.md), Mac D0 parity, p99 and missed frames separately. Existing actor inputs may still leak hidden state. **Simulator evidence only.**

## Frozen implementation and audit

- [Assignments](xpanel.py) use PCG64. Development: permute 124 maps with seed 81563000, take 32, first 24 to train. Test: permute with 81564000, use all 124. In order, use successive world seeds starting at the respective base, one per map × track, duplicated across both seats. Independently shuffle each player's slots in a common authored triple against 70B; on stress, candidate takes three concrete draws with replacement (2–38 except 12/15; **unlike R01, no Random**), rival is one of seven W5 specialists with one of its own kits. Cycle the authored mix and specialists by shuffled blocks. These are fresh worlds, **not** held-out maps or opponent lineages.
- One independent policy seed per fixture from PCG64 `[81562177, is_test]`. Use `(policy<<32)|(seat<<6)` as base. Raw streams +32 (candidate), +33 (rival); decision `n` key = base + `256*n`, proposals +1, paired six-decision teacher streams +2/+3. [Menu](MENU.md) specifies its shuffle. P draws from PCG64 `[key>>32, key&0xffffffff, 81560001]`. Standard reservoir over eligible indices with PCG64 `[policy,seat,81562005]`, sort retained roots chronologically. Two raw passes must reproduce the action + telemetry hash and eligibility exactly. Refit [the fixed rule](FIT.md) from disk before testing and during verification.
- q32 FORM_BODY on, no periodic spawns, D0 repeat four, cap 10,800, 142B EMA, FP32. [Candidate](seat.py) receives its own row with `[4764:4812]` zeroed (preserve trailing geometry), own mask/state and local streams; no candidate search on test. Separate rival handle advances both rows internally **after** candidate choice. Compare raw, proxy, recurrent hash and rival action through first divergence, P/S menus through divergence, and trajectory hashes under identical choices. Record calls, eligibility, overrides, activations, outcomes and overflow. [Calibration](CALIBRATION.md) and native tests are preflight only. The live shim is unchanged; in particular its sampler is not this one.
- `run.sh --smoke` from this directory (or via its path from repo root) prints the input pin and requires two off-panel seats, four teacher labels each, actual P/S overrides under a dummy rule, raw/menu and poisoned-input parity. Launch once with `run.sh --pin PIN` in a clean environment. `ulimit -t 5400` for the trial process including smoke but excluding compilation. Immutable code/docs, binding, assignments and model inputs; fresh output directory. Before scoring, hash development, model, diagnostics and randomized within-triple key; no reading beyond progress/error until `done.json`. Then `CUDA_VISIBLE_DEVICES='' nice -n15 native/artifacts/rl/venv/bin/python -B train/research/rank_transfer/verify.py native/artifacts/rl/rank_transfer01 --pin PIN` from repo root. Keep reports outside this hashed directory. No retries or partial inference.
