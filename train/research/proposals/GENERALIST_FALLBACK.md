# GF01 · If DC01 does not nominate broad: put the concentrated kits inside self-play

**Proposal, 2026-12-12. Nothing run, launched, reserved or frozen.** Research sub-agent pass over repo source, closed reports and public papers only. No DC01 artifact, sealed or partial panel, or participant data was read. Applies only if DC01 closes, verifies and does **not** nominate broad G ([rule](D0_CONTROL.md)). Candidate design, not preregistered, not authorized. No paid compute, no human data, D0 on every seat.

**Precondition, to be checked by whoever reads DC01:** Require `target_stress=true` (≥3 pp R−G, lower >0, both seeds and pooled late-as-draw positive). Otherwise do not fund GF01; failure would not identify why D01 worked. A separate broad concentration nomination takes precedence over this fallback.

## The premise worth challenging

1. **The key continuation studies share a frozen opponent.** D01, DC01 and BR01 train 100% against frozen B; HS01, TL01 and Mx01 `ordinary` one third. A response to a fixed opponent is the opposite of a robustness objective ([Johanson et al. 2007](https://johanson.ca/publications/poker/2007-nips-rnash/2007-nips-rnash.html); [PSRO](https://arxiv.org/abs/1711.00832) names the overfitting). A broad DC01 null is what that predicts. It is not evidence that the incumbent has no D0 headroom.
2. **A broad mean can hide weakness to kit choice. One exhibition track allows free choice.** Closed numbers on what picking is worth against B:
   - an opponent choosing the best of four kits takes B from 49.75% to 36.86% (retrospective, fitted selector; [OPPONENT](../next_trial/OPPONENT.md));
   - B's own weights on the four Close Brawl kits already score 66.49% against B, and a 22-minute responder scores 81.98 / 81.69% ([D01](../defense_audit/RESULTS.md)).
3. **Missing training contrast.** D01 trains the attacker and TX01 tests it. DC01 measures re-attack against G but G trained against B, not a co-adapting specialist. Here the broad player must learn to defend while the attacker learns the kit.
4. **The queued defence fix is the wrong test at the wrong price.** The [24-student option](../exposure/README.md) is 9.44B learner decisions at a 1/12 dose, uses W4 teachers that did not beat B on their own kits (−1.16 [−5.76, +3.44], [Tch01](../teacher_audit/README.md)), and scores students against fixed attackers.

## One change

Take the Mx01 `ordinary` continuation ([recipe](../mirror_train/README.md): 64 current-vs-current worlds, 64 against four frozen D0 copies of B, 16,000 × 24,576 = 393,216,000 learner decisions) and change **only the kit source**: `--loadout-pool all-1` becomes `--loadout-set T`, without `--loadout-learner-first`.

- **GF table:** 256 rows. 128 are asymmetric: one seat holds one of the four ordered Close Brawl kits (32 rows each, 16 per seat), the other a broad triple from the 35 concrete IDs. 128 are broad against broad.
- **W table (control):** the same 256 rows with every Close Brawl cell replaced by a broad draw, DC01-style, all other cells byte-identical. Same finite-table sampling, so the contrast is the kit content and nothing else.
- In a self-play world both seats are the learner, so one row trains the attack and the defence against it at once, and the attacker can change along with the defender. In a frozen-B world the learner lands on a random seat ([`bopl_draw_config`](../../bopl_puffer.h#L1572-L1584) writes the row as given; with four empty introspection tables the seat draw is at lines 1639–1642 and read back at 1916–1917).
- Nominal dose by resets: about 98M attacking decisions on the four kits (40% of a D01 responder's 245.76M), 98M defending against them (two thirds of that against the current self), 197M broad. Asymmetric games probably end sooner, so the realized decision share will be lower. Report completed games, boundary-witnessed configurations, reconstructed resets and bounds on decision shares; boundary snapshots do not identify within-rollout reset times. Do not tune the dose.
- No frozen exploiter, teacher, new loss, action edit or trainer change. Fresh optimizer, final raw only, D0 for the learner, both self-play seats and every bank, checked by live readback.

## Why this could help against players the lineage has not met

- **Concentrated D0 practice is the only closed learning effect here that carried to foreign weights.** [TX01](../transfer_audit/RESULTS.md): +10.00 pp on rotated slots, +7.35 against K2 and +12.65 against S2. The gain is early: +14.31 of the +15.34 comes in games ending by 600 ticks ([response_behavior](../response_behavior/README.md)).
- **A deep pilot of a chosen kit who ends games early is the one thing a stranger can be that B's relatives are not.** 45% of B-family games reach the ≥6,960-tick proxy ([transfer_check](../transfer_check/README.md)), but that does not measure how often it sees aggressive openings. Asymmetric rows may produce those states, with no human data and no style reward. The published archive comparison in that report is confounded and is not used.
- **Falsifiable predictions:** GF keeps a material part of R's attack on its kits; a deep attacker scores less against GF than against W; neither costs broad play. Any one can fail on its own.

## Did this already fail here?

Not run at D0. Four near misses set the design:

| Closed result | What it constrains |
|---|---|
| X2D, 1B decisions against one frozen exploiter at 100% dose: target +65.9 / +39.5 pp, broad −16.6 / −10.0 ([TEACHERS](../next_trial/TEACHERS.md)) | Half the rows stay broad; breadth is a gate, not a footnote |
| l2 league: the main went 0.284 → ~0.40 against a fixed drill exploiter in ~20M steps, while a fresh specialist's margin stayed flat. Starting from the newest main confounds attack strength and target strength ([EXPLOITER-GAPS](../../../native/rl/research/EXPLOITER-GAPS-2026-10.md)) | Defence against a fixed attacker is learnable. Attackers in any assay must start from a fixed prior, never from the target. The revised BR01 step 3 also uses B initialization |
| B's lineage met frozen Close Brawl specialists at D9 (210,019 W3 games in the S4 body alone), yet a fresh D0 responder gains +15.34 on those kits | Pool exposure to frozen specialists did not close it. GF differs in piloting the kits itself, co-adapting, at D0 |
| The lineage recipe already mixes 30% authored kits; Mx01 mirror, KX01 and KX02 aborted unscored | Mixing has precedent but was never isolated. No evidence either way from the aborts |

## Comparison

Two seed blocks with disjoint worker XOR sets, arm order reversed in block two: **GF₁, W₁, W₂, GF₂**, plus unchanged **B**. Fixed deep attackers, all trained against frozen B from B's weights: the two closed Close Brawl responders (**R_CB**), and two new Magnet Pull responders (**R_MP**, the existing [response recipe](../response/README.md) with `--family magnet-pull`, new output root).

All play D0 both seats, DC01 fixture conventions, new collision-checked stream bases, 124 maps, both seats, kits follow roles, score 1/½/0.

| Panel | Who plays | Games |
|---|---|---:|
| A · attack | B, W₁, W₂, GF₁, GF₂ on the four Close Brawl kits vs B, K2, S2 with fresh defenders outside all training tables | 14,880 |
| B · defence | Same five as defenders on fresh broad kits vs {B, R_CB×2} on Close Brawl kits and {B, R_MP×2} on Magnet Pull kits | 29,760 |
| C · broad | Same five vs K2, R2, 70B, S2; iid and permuted-authored cells; two blocks each | 19,840 |

Four primary contrasts (G1, G2 and two G3 halves), map-paired, approximate simultaneous 95% intervals using 2.498 × SD/√124 (half-width 2.24 / 3.36 pp at map SD 10 / 15). Breadth is a demanding noninferiority check: a true tie may often fail. Hold for precision redesign (below). Two seeds give scenario intervals conditional on these actors, not training reliability.

| Gate, fixed before any score | Rule |
|---|---|
| G1 attack kept | GF−W on A ≥ +5 pp, lower > +2, positive per seed and against K2 alone |
| G2 defence learned | R_CB scores ≥ 3 pp less against GF than against W, lower > 0, both seeds |
| G3 breadth held | GF−W on C: lower bound > −2 pp on the K2/R2 half and on the 70B/S2 half |
| Guards | G1 and G2 remain positive, each G3 half above −2 pp with ≥6,960-tick games recoded as draws; GF−W late rate ≤ +5 pp, timeouts ≤ +1 pp per stratum |

**G2 interpretation.** Report the raw defence gain against each responder, the corresponding gain against the unadapted B on identical kits, and their difference (positive = selective defence). Also report GF and W against the original B defender. W falling below B is not proof that GF improved on B. Raw G2 alone does not identify adaptation-specific defence.

**Precision veto before any GPU reservation.** For planning under iid Gaussian paired map differences with true breadth gain zero, `scipy.stats.nct.sf(2.498, 123, 2*sqrt(124)/sd_pp)` gives per-half noninferiority power 88.6%, 68.1%, 39.6%, 24.1%, 16.0% at SD 6, 7.5, 10, 12.5, 15 pp. Joint power cannot exceed the smaller marginal; the halves need not be independent. SD ≤6.66 pp gives about 80% per half, ≤5.88 pp about 90% each (≥80% for both by union bound), before other guards. Do not launch this full design on assumed precision. Estimate block and persistent map variation from closed paired fixtures, then cost additional independent blocks. If the only claim is the conjunction, consider separate one-sided 5% intersection-union tests, keeping simultaneous intervals for reporting. Decide and review before a new freeze; never change DC01.

**Early and late.** Split every contrast at 600 ticks and at 6,960. The expected mechanism is more attacker wins by 600 and fewer defender losses by 600. A defence gain that appears only as more sudden death is stalling and fails the guard.

**Exploitability.** G2 uses attackers whose kits GF saw but whose weights it did not. The Magnet Pull half of panel B is descriptive and is the most informative number in the study: neither arm ever held or faced those kits concentrated, so a drop would suggest some transfer to this second family; a null could reflect low power. Neither is a certificate. Only after a full pass, train fresh responders from B's weights against each frozen finalist and B (5 jobs if four finalists, ~2 h) and cross them on fresh fixtures. That is the check for the Go pattern, where defences stopped known attacks and "none withstand freshly trained adversaries" ([Tseng et al.](https://arxiv.org/abs/2406.12843)).

**Opponent overlap, stated plainly.** Training opponents are the current self and frozen B. R_CB: unseen weights, seen kits. R_MP: unseen weights, no intentional concentration on these kits; report accidental overlaps. K2 and R2: foreign weights listed in a league pool, actual exposure uncertain. 70B and S2: sibling and ancestor. No competent stranger exists locally ([BR01](BROAD_REPLICATION.md)).

| Outcome | Reading | Next |
|---|---|---|
| G1, G2, G3 pass | Evidence of attack and defence within the tested breadth margins | Six-seed replication on two families, plus the fresh-attacker assay, separately frozen |
| G1 and G3 pass, G2 fails | Attack passes; insufficient evidence of defence | Use it for kit choice only. Drop exposure students |
| G1 fails | Attack criterion missed at this dose | Close this dose, not all repertoire methods |
| G3 fails | Noninferiority not established | Close |
| G2 passes, Magnet Pull drop ≈ 0 | Transfer unresolved | Retire the four-kit student campaign: no evidence to fund it |

## Cost and smallest kill test

| Item | Basis | GPU-hours |
|---|---|---:|
| 4 continuations × 393.216M | The one completed Mx01 `ordinary` job took about 35 min | 2.3 |
| 2 R_MP × 245.76M | D01 pair took 2,710 s | 0.75 |
| 64,480 games | ~29 games/s at the D01 gate; R2 games run longer | 0.8 |
| Canary and parity pilots | | 0.3 |
| **Nominal** | Local 5070 only | **4.2** |

Cap 6.5 h. Close each job as its own unit so a desktop veto waits between jobs.

**Optional separate kill test, about 1.5 h extra:** a disposable seed pair (GF, W) and B, on 14,880 games with independent fixtures: attack vs B and K2 (5,952), defence vs both R_CB (5,952), broad vs K2 and 70B (one block per cell, 2,976). Count the screen against the 6.5 h cap; do not use either selected endpoint in the main panel. Stop the study if the attack point estimate is under +3 pp **and** the defence drop is under 1.5 pp, or if the broad point estimate is at or below −4 pp. A pass promotes nothing and those fixtures are never reused.

## Strongest objection

**Depth here is per kit, so a pass returns a bill, not a generalist.** A Beam fine-tune's edge carried to other mains and to unseen slot orders, but not to other kits (2026-12-06 `gpu_eval` measurement, session notes only, not a repo report). TX01's per-kit lifts ran from +1.81 to +15.60. If GF01 passes, the natural reading is a net deep on four ordered kits. With 35 IDs there are 42,875 ordered triples and 7,770 unordered multisets (6,545 without duplicates). Even granting free slot-order transfer and no forgetting, equal nominal exposure over multisets would cost ~191B attacking decisions, or ~764B total at a 25% attacking share. This is a scale illustration, not an estimate of the dose required. The only readout that could change that, the Magnet Pull drop, is descriptive on two seeds.

Two smaller objections. A null is ambiguous: GF differs from R in dose and in facing a moving defender, so "depth needs exclusivity" and "depth needs a static target" are not separated. And no opponent is a verified new competitive lineage; this cannot measure human strength.

## Code and what is not verified

- A `mirror_train` trial variant taking a table, with the `dc_train` boundary audit for table rows; a table builder with CPU tests and native two-world-type replay (the DC01 seat swap is **not** applicable); a `dc_panel` fixture variant with the K2 and R2 loaders BR01 already needs; a new output root for the Magnet Pull responders.
- I read `bopl_draw_config` and the parser rule for `--loadout-learner-first`; I executed nothing. `--loadout-set` with `--historical-every 2` ran in the league loop on the installed build but not on the repaired FP32 build at D0, so the canary must witness dealt kits and seats in both world types.
- Throughput comes from closed runs with different geometry. Paper claims were checked against abstracts only.
