# Is S0 a fair starting point for HS01?

**No. Do not launch [HS01](../proposals/FABLE_GENERALIST.md) from S0 as specified.** Offline analysis, 2026-12-12 ET. No games sampled or scored, nothing trained, no GPU.

S0 is the proposed edit of the 142B EMA (B): copy the all-slots chord rows (codes 14, 15) and their aim blocks onto the six single-slot codes, then run under the single-slot mask. On B's own 4,144 forced D0 development decisions it presses abilities about as often as B, but it stops being B in three ways that the proposal does not price:

1. **It loses 44% of B's ready-press probability before any learning, not necessarily 44% of activations.** Probability of pressing a ready slot falls from 8.38% to 4.69% of decisions (leave-one-round-out 6.96–8.88% vs 4.13–5.01%). The loss is largest, 57%, in the 1,613 decisions with exactly one ready slot, where there is no slot choice to explore.
2. **B already selects at three-ready states, and S0 erases it.** Only 51% of B's request mass there is on codes 14/15. The rest is partial chords and one live single (jump + slot 3), which send 42% of its ready-first casts to a slot other than the first. S0 overwrites that row and swaps in a different aim block: 38% of conditional aim mass moves.
3. **A near-identical surgery was run on Dec 10 and slot choice re-collapsed.** After 1.0B learner decisions the revived policy sent 86% (two ready) and 78% (three ready) of its casts to the lowest ready slot, up from 40% and 31% at the edit.

Consequence for the HS01 readout: `HS − S0 ≥ +5` can pass by PPO relearning not to press unready slots, and `HS − W` starts from a deficit unrelated to slot choice. Neither isolates selection.

## What was measured

[Report](report.json) · [code](project.py) · [tests](test_project.py). The [actor drift](../actor_drift/README.md) replay is reused unchanged and its whole report is asserted: 14 archived development rounds, P2 seat, recomputed at D0, repeat four, FORM off, privileged fields blanked. The [button support](../button_support/README.md) counts (445 recorded requests, 114 with two or more ready legal singles) are asserted too. Every figure below is an expectation under each policy's own distribution at B's recorded history, one weight per decision, not a count of sampled actions.

Three distributions over the same legal single-slot codes:

- **S0**: the row edit plus mask. With a bias-free actor this is exactly a gather of B's logits (checked against the edited 165 × 512 matrix on every decision, error < 1e−9).
- **T-priority**: B's joint moved onto the first ready pressed slot under the proxy. Keeps request, jump, aim and proxy slot, not necessarily actual entry.
- **T-uniform**: the same, but the slot is drawn uniformly from the ready legal singles. Keeps request, jump, aim and ready-cast timing; changes only slot choice. This is what S0 is meant to be.

Both targets are offline, not policies. Throughout this report “ready cast” refers only to a proxy. [SF01](../slot_fit/README.md) uses a different uniform target (all legal singles); [slot SC01](../slot_fork/README.md) tests native execution on separate sampled tapes. Neither is reachable by copying rows, because the target logit depends on which slots are ready and the copy does not.

### Timing, jump and ready-first outcome

"Ready cast" is a press covering at least one strictly ready slot. "Dud" is a request covering none.

| Free decisions | n | Request B → S0 | Jump B → S0 | Ready cast B → S0 | Dud B → S0 | Request × jump TV | Outcome TV |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 4,144 | 11.42 → 11.87% | 17.47 → 18.35% | 8.38 → 4.69% | 3.04 → 7.18% | 2.23% | 6.80% |
| 0 ready | 663 | 16.32 → 17.06% | 19.57 → 20.41% | 0 → 0 | 16.32 → 17.06% | 1.61% | 1.43% |
| 1 ready | 1,613 | 12.20 → 13.92% | 17.16 → 18.87% | 11.35 → 4.83% | 0.84 → 9.09% | 2.45% | 9.41% |
| 2 ready | 1,390 | 8.46 → 8.22% | 16.99 → 17.44% | 8.15 → 5.51% | 0.31 → 2.70% | 1.61% | 6.14% |
| 3 ready | 478 | 10.61 → 8.34% | 16.96 → 16.40% | 10.61 → 8.34% | 0 → 0 | 4.12% | 7.42% |

Outcome is the five-way split no request / dud / ready-first slot 1, 2, 3. On the 445 recorded requests its TV is 40.3%, and ready cast falls 52.8 → 27.4%.

The mean request rate hides the per-decision movement. On recorded requests the request log-odds shift has median +1.03 (three copies of one logit is +1.10) with a 5–95% range of −8.3 to +25.5 nats. No decision in these histories is latched, so the committed-chord hold that survives the single-slot flag never arises here; 96 decisions carry a Bow release mask, which both policies obey.

### Aim and slot

| Free decisions | Conditional aim TV, B vs S0 | B request mass on 14/15 | Lowest-ready share of casts, B → S0 | Slot entropy (nats), B → S0 |
|---|---:|---:|---:|---:|
| 0 ready | 3.3% | 96% | | |
| 1 ready | 13.6% | 86% | | |
| 2 ready | 22.1% | 74% | 86.3 → 48.3% | 0.016 → 0.670 |
| 3 ready | 38.4% | 51% | 58.2 → 33.3% | 0.159 → 1.099 |

Aim TV compares the 256-bin aim given a request, weighted by B's request probability; overall it is 16.0%, and 14.8% when compared per fired slot. B's request mass by code is 71.6% on 15, 10.1% on 14, 6.3% on 12, 5.3% on 13, 4.5% on 9, 1.3% on 7 and 0.9% on 11. B's three-ready slot split is 58 / 25 / 16% at 0.16 nats per decision: a state-dependent choice, not a fixed priority.

### Distance from the two targets

| Free decisions | S0 vs T-uniform, joint TV | S0 vs T-priority, joint TV | T-priority vs T-uniform (the intended change) |
|---|---:|---:|---:|
| All | 8.06% | 9.18% | 2.13% |
| 0 or 1 ready | 12.06% / 10.41% | same | 0 |
| 2 ready | 4.49% | 6.65% | 3.97% |
| 3 ready | 4.95% | 8.42% | 6.98% |

S0 sits almost four times further from the uniform-slot target than that target sits from B. 74% of that distance comes from decisions with at most one ready slot. KL(T-uniform ‖ S0) averages 0.73 nats per decision (0.42 buttons, 0.31 aim) and 4.56 on recorded requests. T-priority itself carries B's 0.016 / 0.159 nats of slot entropy, so a function-preserving start gives almost no slot exploration: the two goals cannot both be had from a copy.

## Legality and the proxy

- The edit changes 60 actor rows on the real matrix: 6 button rows, 54 aim rows, no hold row. Layout offsets are asserted against `eval/layout.py`.
- The single-slot mask follows [`bopl_mask_controls`](../../bopl_puffer.h#L1365): a locked hold returns before the filter, release bits apply first. All six singles are legal on every unlatched decision apart from release windows.
- The ready-first proxy named the slot that actually activated in 71 of the 73 archived activations, with no wrong slot; the other two fired in windows whose recorded press covered no slot ready at decision start. No window had two activations.
- **Ready is not castable.** Of 310 recorded requests pressing a ready slot only 71 activated. [Entry](../../../native/src/rollout/mod.rs#L12430) also needs the body out of an ability, grounding for ground-only abilities and ability-specific conditions. Absolute cast rates above are therefore about four times too high; the B-to-S0 ratios use the same proxy on both sides.
- The telemetry fields named `dash/bow/platform_activations` are slot-indexed (`ability_activations[s]`), not ability-indexed.

## The earlier surgery

`train/surgery.py --revive-buttons` (Dec 10, [launcher log](../../../native/artifacts/rl/v5_h512_s4/launcher.log)) copied codes 14/15/13 onto the singles at 0.96×, cloned their aim blocks and damped chords to 0.35×. It ran from the 41B S3 champion for about an hour (1.03B learner decisions) and stopped; no evaluation of it is recorded locally. Its checkpoints on the same histories, legacy mask:

| Checkpoint | Request | On single-slot codes | Lowest-ready share, 2 / 3 ready | Slot entropy, 2 / 3 ready |
|---|---:|---:|---:|---:|
| S3 parent | 12.86% | 0.01% | 89.6 / 63.7% | 0.012 / 0.087 |
| Revived init | 12.81% | 12.81% | 40.2 / 30.5% | 0.581 / 0.968 |
| +1.0B learner decisions | 8.90% | 8.72% | 86.0 / 77.8% | 0.188 / 0.304 |

Singles kept the request mass, so the revival held. Slot choice did not: it went most of the way back to lowest-first, and request rate fell 31%, with a base entropy coefficient four times HS01's (0.002 vs 0.0005) and 2.5 times its budget. This is not HS01: delay 9, chords legal, a different trunk, league opponents, evaluated here at D0 on 142B's histories. It is the closest precedent and HS01's own fail rule is "above 95% lowest index". The cloud variant with chords zeroed and the mask on (`cloud/modal_bopl.py`, `arm_a_single_slot`) has no result in this repository. B's sidecar records no surgery; whether B descends from a revived line is not established.

## Decision

1. **Hold HS01.** Do not spend the ~3.5 GPU-hours on S0.
2. **Make R03 blocking.** The proposal's CPU check (chord menu vs single-slot menu) costs ~1.2 CPU-hours and now matters more: B's partial chords already select at three-ready states, so R01/R02 may have measured timing.
3. **If slot choice is still worth a test, change the start, not the budget.** Fit the 60 rows with the trunk frozen to T-uniform (or a T-priority/T-uniform mix) on unscored B states, and add a T-priority arm to price the mask alone. Gate the fitted start on this panel before any GPU: ready-cast and request × jump within a preset band of B at zero and one ready, aim TV near zero. That needs fresh rollouts and its own freeze; none of it was done here.
4. **Fix the readout either way.** Replace `HS − S0` with a contrast against a function-preserving single-slot start, and track lowest-ready share during training, since the Dec 10 run shows the collapse is gradual.

## Limits

- Forced histories are B's. S0 would leave them after its first different action, so this is a step-zero, one-step comparison and says nothing about compounding or wins.
- 14 rounds from one session, P2 only, three kits (ten rounds on one), human opponents, delay inferred as 9 and recomputed at 0. Rounds are correlated; per-round request rates span 4.6–42.3%. Ranges quoted are leave-one-round-out, not confidence intervals.
- The proxy ignores castability, readiness changing inside the four repeat ticks and anything a chord does on later ticks.
- T-priority and T-uniform are definitions. Whether 60 rows can represent them at the frozen trunk is untested.
- The Dec 10 comparison is confounded as listed above.

## Reproduce

From the repository root on CPU 7, no PAUSE marker set. About 30 CPU seconds.

```bash
set -o pipefail
d=train/research/slot_projection
P=native/artifacts/rl/venv/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
nice -n19 taskset -c 7 "$P" -B -m unittest train.research.slot_projection.test_project
nice -n19 taskset -c 7 "$P" -B "$d/project.py" | cmp - "$d/report.json"
```
