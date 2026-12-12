# BR01 · Does a positive broad G−B survive new seeds, foreign opponents and a fresh attacker?

**Design only, 2026-12-12, written while DC01 training was open.** Nothing launched, reserved or frozen. Built from closed results and source only: no DC01 outcomes, sealed or partial panel, or participant data was read. Applies only if DC01 closes, verifies and nominates G ([rule](D0_CONTROL.md): broad G−B ≥2 pp, lower >0). Otherwise retire this file.

## Is this the right next test?

**The first ten minutes are. The other six hours are only worth it if those ten minutes do not kill the result.**

- **Opponents, not seeds, are the likely weak point.** G trains 100% against frozen B, and DC01 scores broad play only against B's sibling and ancestor. 70B has the same init hash (`dc29365c…`) and seed (115) as 142B. S2 sits on the same chain: P1 → S1b → S2 → S2c → S2c_w2 → S3 → S4_clean → 142B, each init hash matched to the previous EMA. Transfer within this family could exaggerate progress. In closed [TX01](../transfer_audit/RESULTS.md), on different fixtures from DC01, the D01 responders gained +12.65 pp against S2 but +7.35 pp against K2.
- **Seed noise looks small for mature continuations.** Three closed seed pairs differ by 0.29 pp (D01 gate scores), 1.40 pp (TX01 lifts) and 0.95 pp ([zero-delay](../../../docs/ZERO_DELAY.md) continuation), not independent estimates of a variance component. Six seeds are still needed, because two cannot give a usable spread.
- **G is not a recipe anyone would scale.** Frozen-B-only on a 256-row table risks overfitting with more steps. A replication would show short-run headroom on the tested rivals. A candidate to test is the self-play mix (Mx01 `ordinary`, never scored). If BR01 replicates, add six seeds of that arm on the same per-seed fixtures (cost separately at its own horizon; B scores already in hand) instead of another G study.
- **Expect shrinkage.** This runs only after a threshold crossing, so the falsifier is anchored at the +2 pp nomination margin, not at DC01's point estimate.
- **None of this measures human strength.** It only stops us scaling a lineage artifact.

## Opponents actually on disk

| Opponent | File under `native/artifacts/rl/` | Relation to 142B | GPU path | Role |
|---|---|---|---|---|
| K2 | `benchmarks/k2-s912/policy-1333395456.bin` | Foreign weights (h256, non-AR, writer 16). Listed in a v5 league pool; actual exposure unverified. | Proven: H01, TX01 | **Primary** |
| R2 | `benchmarks/R2-s7211/policy-666697728.bin` | Foreign h256 Drill exploiter of `l2-main`, writer 48. Also in the pool. | Proven: H01 | **Primary** |
| opt2, le1, B2 | [anchor panel](../anchor_panel/README.md) pins | Separate scratch and league h256 lines. opt2's descendants are in the pool. | CPU preflight only | Not used: reserved |
| 70B, S2 | DC01 broad rivals | Sibling and ancestor | Proven | Replicates DC01's own estimand |
| Fresh response | [response recipe](../response/README.md), new target | Lineage child, but adaptive | Proven: D01 | Vulnerability assay |
| H01 scratch ×8 | `horizon01/*/checkpoints` | D0-native policies newer than 142B; ~20% vs 142B ([B02](../b02_read/RESULTS.md)) | Same arch | Not used: too weak to detect a gain |
| Hard scripts | `gpu_eval` bot names | Non-neural; 142B wins 237/260 ([SC01](../script_compare/RESULTS.md)) | Proven | Not used: ceiling |

**No strong never-seen local rival verified.** "Beyond the lineage" here means foreign weights, architecture and training history, not unseen.

## Protocol

All play: D0 both seats, Rust FORM_BODY on, no pickups, warmup 240, stocks 0, cap 10,800, FP32 with TF32 off, unit temperatures, score 1/½/0, no exclusions, kits follow roles. New stream bases checked with `dc_panel.fixture.check_streams`. Two cells as in DC01 broad: independent concrete triples, and two distinct authored kits independently permuted.

**Step 0 · evaluation only, ~10 GPU-min.** B and the two existing DC01 G endpoints against K2 and R2: 2 rivals × 2 cells × 6 blocks × 248 = 5,952 games per pilot, 17,856 total. **Stop the study if pooled G−B is ≤0.** Spend no training budget on this branch. This is a resource screen, not evidence of no effect or of lineage specificity. A positive result only permits review of the replication. The original G endpoints are selected as a group, so neither enters the primary replication.

**Step 1 · six fresh G seeds, ~2.5 h.** Leave J01 and the anchor slots untouched. Pick and collision-check new seed blocks before freeze. Start from the pinned B, using DC01 G via `response.run.command(seed, dest, parent=142B)`: 192 workers, two frozen-B banks, fresh optimizer, 10,000 × 24,576 learner decisions, final raw only. First run a separate disposable 100-update canary. No extra training based on interim scores.

Preserve the **defender sampler**, not just its marginal ID distribution. `response.run.lineups` accepts only the original seeds; implement a separate version and prove byte equivalence on D01's ordered seed list. Draw `choices(IDS,k=3)` rejecting previously used unordered triples, append to the four ordered attack kits repeated 64 times, then shuffle, all with `response01-{seed}`. Only then replace the learner columns, with successive `choices(IDS,k=3)` from `DC01:{seed}`. For the six independent replication units, reset the defender exclusion set per unit (unlike the two linked DC01 tables); keep and report coincidental overlaps across units. Verify each table and observed exposure including seat and opponent order. Training RNG, table, and evaluation draws vary together.

**Step 2 · paired panel, fresh fixtures per seed.** G_i and B play identical tasks within each unit. Reuse the fixed map catalogue, not the RNG draws, across units. No anchor fixture: the proposed slots collide with another design and the same anchor tasks across seeds would not replicate evaluation noise.

| Panel | Rivals | Games per pilot per seed | Total |
|---|---|---:|---:|
| Foreign weights (primary) | K2, R2 | 5,952 | 71,424 |
| Lineage (descriptive) | 70B, S2, one block per cell | 992 | 11,904 |

**Step 3 · vulnerability tripwire, ~1.6 h training.** Preselect the first three G seeds and B as assay defenders. Use the same **B initialization**, fresh optimizer, Close Brawl table, training seed and budget for each of four new attackers. Change only the two frozen banks to the assigned defender, in order G₁, B, G₂, G₃. The existing response command ties the bank to initialization: this requires separately tested bank loading and readback. Do not rely on an init change. Use a fresh defender table disjoint from D01's. Cross all four new attackers, both historical R_B and unadapted B against **every** assay defender on identical new fixtures (exclude training defender multisets; 2 blocks per ordered attack kit × 4 × 248 = 1,984 games per matchup). Total 7 × 4 × 1,984 = 55,552.

- Fresh exploit lift L(D) = score of the fresh attacker trained against D minus score of B, both attacking D. Do not use a historical lift for the baseline.
- Carryover C(D) = mean score of the historical attackers minus B on D. Also report highest attacker score and identity against each D, without a confidence claim on the maximum.
- This is a tripwire on a prespecified subset. Before any scaling claim, repeat with equal-budget fresh challengers against **all** actual finalists and B, fully crossed, on new fixtures.

## Decision rule

Unit of analysis is the training seed, n = 6. For each seed, d_i = G_i − B on the off-lineage panel: average within map, then equally over seats, blocks, cells and rivals. With mean d̄ and sample SD s, the one-sided 95% bounds are d̄ ± 2.015 s/√6.

| Outcome | Condition | Action |
|---|---|---|
| **Replicated** | Lower bound >0, at least 5 of 6 seeds positive, pooled d̄ still positive with each pilot's ≥6,960-tick games recoded as draws | Consider a self-play-mix comparison subject to guards |
| **Refuted at the margin** | Upper bound <+2 pp | Close G; do not scale D0 continuation on this evidence |
| Both at once | Real but under 2 pp | Report; not worth scaling |
| Neither | Inconclusive | s is the deliverable; size the next study from it |

- Additional point vetoes (per rival, pooled across seeds): no more than +5 pp late rate or +1 pp timeout on any rival.
- **Assay veto:** if mean L(G_i) − L(B) ≥ +5 pp and all three L(G_i) exceed L(B), flag excess vulnerability and veto further spend on this branch. Compare C(G) with C(B) and L(G) with L(B) separately to detect defense against old attacks only. No absence of a flag is evidence of robustness.
- Lineage minus foreign-weight lift is descriptive; rival strength and composition also differ.
- Primary superiority test, α = 5% one-sided; the upper bound is a separate futility rule, not joint 95% coverage. No added seeds, replaced runs, partial scoring or endpoint choice after any score is seen. The 6/6 sign test (1/64) is reported, not gated.

## Sample size

Independent Bernoulli games at maximum variance would give 0.92 pp SE for a difference of two means at 5,952 games each. This is **not** a bound here: matches are paired and clustered. Assume independent Gaussian **whole-unit** differences (including fixture noise), not a known training SD. Marginal power before the sign, lateness, assay and resource screens is `scipy.stats.nct.sf(t.ppf(.95,5), 5, delta*sqrt(6)/sd)`:

| Whole-unit SD | True +2 pp | True +3 pp |
|---:|---:|---:|
| 0.7 pp | >99% | >99% |
| 1.0 pp | 99.4% | >99% |
| 1.5 pp | 87.4% | 99.4% |
| 2.5 pp | 51.8% | 80.8% |

By symmetry the +2 pp column also describes the marginal futility probability at zero. These are sensitivity assumptions, not fitted priors. Even under normality a 95% interval for the SD is 0.62–2.45× its estimate at six seeds (0.57–3.73× at four). The catalogue and rivals are fixed throughout.

## Cost on the local 5070

| Item | Basis | Hours |
|---|---|---:|
| 6 G + 4 responses, 245.76M each | 173k/s DC01 canary; D01 pair took 2,710 s | 4.1 |
| 156,736 games including Step 0 | ~29 games/s from D01 (11,904 in ~404 s); remeasure mixed-width | 1.5 |
| Canary, parity pilots, startup | | 0.3 |
| **Nominal** | | **5.9** |

Design cap 10 h. Desktop conflicts can end a trial; no post-hoc cell drops, restarts or partial scoring. Step 0 is a separately closed decision; freeze and review subsequent work independently.

## Limits and implementation

K2/R2 are listed in a v5 pool, with historical delay declarations not proof of delivered clocks. R2 specializes in Drill. G is raw after an optimizer restart at D0; B is an EMA with a nine-tick declaration. This contrast cannot identify D0 acclimation. All results are simulator only, not q32 or Unity. One response seed on one kit family cannot certify robustness.

Step 0 must verify DC01 closure and nomination before using G, pin K2/R2 identities from H01 and hash the **actual** mixed-writer native tasks (112 vs 16/48) including parity pilots. Require strict FP32 parity for each preloaded actor. Add variants outside frozen sources for new table seeds, independent bank routing, training receipts and the seed-level scorer. No change to active study code or existing reservations.
