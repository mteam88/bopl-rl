# HS01 · Let the mature policy choose which ability to cast

**Proposal, 2026-12-12. Nothing run, launched or scored for it.** Independent research-lead pass over [STATUS](../../../STATUS.md), the closed results and the trainer source.

**Review decision: hold, no GPU launch.** The [offline projection](../slot_projection/README.md) changed ready-press timing and aim; the [six-row fit](../slot_fit/README.md) failed its retention screen. In [native forks](../slot_fork/README.md), B already bypassed lower executable slots in 539/1,063 comparable windows. The allocation below is historical advocacy, not the queue. Before a different intervention, isolate slot utility at matched timing and aim and measure wins, not a histogram.

## Hypothesis

1. **Neither Mx01 nor DC01 directly changes the action interface.** Mx01 aborted at 14:11 on a desktop guard veto; do not relaunch it. DC01 is worth its ~1 GPU-hour because it is the only test of whether the one large verified learning effect (D01 +15.34 pp, TX01 +10.00 pp) extends beyond four kits. Neither can change *what the policy is able to do*.
2. **The one new intervention is HS01**: copy the incumbent's all-slots chord rows onto its six single-slot rows, then continue training with the existing `--single-slot-only 1` mask. It needs no trainer change, costs about 3.5 GPU-hours with a matched control, and makes a prediction no continuation shares.
3. **Leave about 15 of the 24 hours unallocated** until a gate passes. KX01, KX02 and Mx01 were all lost to desktop contention today, and DC01's reviewed launch was vetoed at 14:23 by a transient headless Chromium. GPU availability is the binding constraint, not compute.

## Why the current interface might impede exploration

The incumbent B (142B EMA) often delegates ability choice to slot priority. This is not universal: on the 114 selected requests below, mean conditional ready-single mass was 9.67% and mean non-lowest ready mass under the first-ready proxy was 17.89%, including chords. Neither is an observed cast rate.

| Verified fact | Source |
|---|---|
| On 114 historical requests with ≥2 ready, conditioning on a request and the recorded jump, B's D0 probability of pressing a ready one alone has median 1.33e−10 (below 1e−6 on 83 of 114 requests). Two 12.288M D0 continuations leave it at 3.08e−10 and 2.24e−10. | [button_support](../button_support/README.md) |
| 3,220 of 3,351 presses with all three slots ready use several ability buttons. | [ZERO_DELAY](../../../docs/ZERO_DELAY.md) |
| Each tick the engine scans slots 0 to 2 and enters the first pressed, ready, castable one. The instant casts I read then `break`. | `native/src/rollout/mod.rs:12437–12447`, `12554–12632` |
| Same weights, same three abilities, different slot order: 38.25% vs 61.75% (39.28% at D0). | [ZERO_DELAY](../../../docs/ZERO_DELAY.md) |
| A privileged ranker choosing among raw plus one single-slot option per legal slot gains +9.17 pp over raw (R01) and +5.80 [2.72, 8.82] (R02). The same ranker on B's own top four gains −1.01. | [rank_audit](../rank_audit/README.md), [replica_audit](../replica_audit/README.md) |

The direct update to a very unlikely button can be tiny. For every unsampled button the policy-gradient term is `−p · d_new_logp` and the entropy term is `d_entropy_head · p · (−ent − logp)` (`train/pufferlib-bopl.patch:2933–2942`, repeated at `3261–3268`). Both scale with `p`. This does not bound change in the probability: other logits, shared features, the state distribution, optimizer and occasional samples can move it. The continuations start with B’s probabilities, not a permanent support constraint. The bolt-on routes are closed too: X01 −11.90, E01 below raw, RP01 zero triggers, M00 no gradient signal, BCV01 noisier than raw.

This is a statement about support, not about value. Whether choosing pays is what HS01 tests.

## The intervention

**One checkpoint edit, one existing flag.** The actor is a bias-free 165 × 512 matrix (`eval/policy_v4.py:246`): sixteen 9-row aim blocks indexed by button code, then 16 button rows at offset 144, then 5 hold rows (`eval/layout.py:55–64`). Button codes are bitmasks: jump 1, slots 2, 4, 8.

- For each slot bit `s ∈ {2, 4, 8}`: button row `144+s` ← row `144+14`; row `144+s+1` ← row `144+15`; aim rows `9s…9s+8` ← `126…134`; aim rows `9(s+1)…9(s+1)+8` ← `135…143`. Sixty rows change. Every other byte, including all chord and hold rows, is identical to B. Call the result **S0**.
- Train from S0 with `--single-slot-only 1` (`train/train.py:694`; mask at `train/bopl_puffer.h:1381`). `--init-weights` checks architecture only (`train/train.py:1458–1470`), so the flag differs from the parent sidecar legitimately. The actor is an AdamW tensor (`train/train.py:331`), so the copied rows can diverge during training.
- At step zero, conditional on an ability request and jump choice, S0 picks uniformly among legal singles at unlocked rows. This does not ensure the chosen ability is usable or preserve request timing. H01's legacy arm logged 13.29 ability starts per 100 decisions (a chord can count more than once, so this is an upper guide). Even a tenth of that is hundreds of slot-choice samples per 24,576-decision update, against about 25 from an exploration floor of 1e−3.
- **Flag hazard to check before launch.** Seat flags are stored as flags + 1, and a bank value of 0 inherits the learner's mask (`train/bopl_puffer.h:500–508`). A frozen B bank without an explicit legacy flag would be silently muzzled to single slots. The live readback must show learner single-slot and every bank legacy, as DC01's worker already asserts for its own arrays.

Everything else is the Mx01 `ordinary` recipe unchanged: 128 workers, 64 current self-play and 64 against four frozen copies of B, 16,000 updates × 24,576 = 393,216,000 learner decisions, the mature optimizer and entropy settings in [response/run.py](../response/run.py), repaired FP32 build, 111 training maps, final raw only. **D0 on the learner, both self-play seats and every bank, verified by live readback** (native bank delay `1` means zero ticks). Legacy committed holds stay; this is slot-only, not the `direct` interface H01 tested.

## Counterfactual and readout

Two new seed blocks with disjoint worker XOR sets, arm order reversed in block two:

- **HS**: S0 init, slot-only mask. **W**: B init, legacy, same command otherwise. **S0**: untrained edit, slot-only. **B**: unchanged.
- HS − W isolates the edit plus mask from extra D0 training. HS − S0 is what learning bought. S0 − B is the price of the edit. W − B is a fresh-seed replicate of the Mx01 `ordinary` question.

Evaluate on the [Mx01 panel design](../mirror_panel/README.md) with new task seeds and its [gates](../mirror_panel/SCORING.md) applied to HS − W: four cells, 124 maps, both seats, 7,936 legs per arm, D0 both seats, FP32, unit temperature. That is 31,744 games. Add one order cell: each of B, W₁, W₂, HS₁, HS₂ against itself on Roll/Beam/Platform vs Beam/Platform/Roll, 2,000 games each, as in ZERO_DELAY.

Cost at the DC01 canary's 173k learner decisions/s: four jobs ≈ 2.5 h, evaluation ≈ 0.5 h at D01's ~29 games/s, canary and checks ≈ 0.5 h. Cap 5 GPU-hours. Close each job as its own unit so a guard veto waits between jobs instead of voiding the group.

## Falsifiers, fixed before any score

| Readout | Reading | Next |
|---|---|---|
| HS − W ≥ +5 pp pooled, simultaneous lower bound > +2, all Mx01 guards, order cell passes | Step-change candidate | Six-seed replication and one long HS continuation, separately frozen |
| Mx01 gates pass but below +5 | Real, incremental | Fresh-seed replication only |
| \|HS − W\| < 2, order cell passes | No material observed edge on these rivals; order parity alone cannot show learned selection | Park. Only an adaptive or human test could revive it |
| HS − S0 < +5, or order cell fails | Insufficient combined evidence at this budget | Close as not executable locally |
| HS − W ≤ −2 with upper bound < 0 | The mask costs more than choice returns | Close |

**Order cell:** HS's Roll-first score must lie in [45%, 55%] while W stays below 43%. This is a sensitivity screen, not identification: uniform random selection could also pass. A learned policy could retain order effects. Also report the slot distribution at multi-ready roots; within 5 points of uniform on every authored kit, or above 95% lowest index, counts as a fail. No retuning of copy source, entropy or budget after reading.

**Non-blocking CPU check (R03, ~1.2 CPU-h on the R02 harness):** add a menu of raw plus three chord casts and compare with the single-slot menu. If chords do as well, R01/R02 measured *when* to cast, which B's support already allows, and HS01 loses its main prior. It does not replace HS01, because a six-decision ranker gated on bad positions cannot see the value of saving an ability.

## The case against, sharpened

1. **The largest verified gain needed no new support.** D01 and TX01 gained 10 to 15 pp while chord frequency fell 0.88 points, and the gain sits almost entirely in games ending by 600 ticks ([response_behavior](../response_behavior/README.md)). The cheapest next +10 is more likely D0 opening play than ability choice. DC01 and `early_swap` are aimed there. HS01 is a bet on a ceiling, not on the nearest gain.
2. **R01/R02 do not isolate selection.** B's own top four covers a castable slot at 36 of 5,516 multi-ready roots ([README](README.md)), so the native menu mostly cannot cast at all. And U − R = −16.99: single-slot choices without a good ranker are poison. That intervention is not S0; its loss is a warning, not an estimate for S0.
3. **Every interface change so far lost or tied**: renewable pilots, H01 direct −3.45, slot-only from scratch winning only in sudden death (306 of 316 net wins). HS01 differs by being warm and keeping committed holds. That is also what every failed variant claimed.
4. **S0 is not function-preserving.** With no bias row, three legal singles triple only the contribution of the full chord relative to no request. Removing the other request codes can reduce total request odds, and each single inherits an aim block tuned to "whatever fires first". HS may spend the budget climbing out of a hole that W never enters. A null at 393M is then a budget result.
5. **Chord dumping may be correct.** 142B decisions of selection pressure chose it, and the mask removes same-window multi-activation. The favourable reading is that priority casting was a D9 adaptation to stale readiness. That is untested.
6. **It can re-collapse.** Button entropy is .0005 × 1.2. Lowest-index-always is one saturation away.

## The 24 hours

| Item | GPU | Call |
|---|---:|---|
| DC01 full and panel, as frozen | ~1.1 h | Run. Pivotal for the D01 effect |
| HS01 | ~3.5 h, cap 5 | Run after DC01 closes |
| Mx01 relaunch | 0 | Drop. W − B covers `ordinary`; the mirror arm is a kit-sampling knob |
| Reserve | ≥15 h | Release only against a passed gate |

Pre-commit DC01's two readings now. If broad G − B passes the frozen gates, replicate on fresh seeds and opponents. A target-only R − G gain does not identify concentration: pairing and reuse changed too. Follow the [DC01 decision rules](D0_CONTROL.md), not a default 24-student campaign.

## Claims

- **Simulator:** HS01 can show that a slot-choosing continuation beats or loses to a matched legacy continuation on related rivals at D0, and whether slot-order sensitivity disappears. Two seeds give scenario intervals, not training reliability.
- **Human:** none. No result here bears on human strength. The human-relevant hypothesis, that priority casting is predictable and baitable, is untested and needs the human track.

## Not verified

No code or game was run. I read but did not execute the `single_slot_only` evaluation path (`eval/gpu_eval.py:175, 371, 424`) or the bank-flag load path. I did not read every branch of the ability-entry loop, so how form abilities and instants chain across the four repeat ticks of one chord is unconfirmed. I did not check that the installed binding matches the patch lines cited. Throughput comes from the DC01 canary, D01 and the one completed Mx01 job (about 35 minutes), which use different geometry.
