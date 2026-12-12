# Phase challenge · is the gain tied to a synchronized opponent?

**Development proposal and unscored CPU smoke, December 12, 2026.** No panel launched, no candidate selected. A policy trained against other agents acting on its own decision ticks might rely on that timing. Perturb only the rival's opening interval. This is **not** an observation or transport delay, an estimate of how people play, or a promotion test.

| Agent | Episode ticks that start decisions |
| --- | --- |
| A (challenger or matched control) | 0, 4, 8, 12, 16, … |
| B (fixed S2, sync) | 0, 4, 8, 12, 16, … |
| B (early) | 0, 3, 7, 11, 15, … |
| B (late) | 0, 5, 9, 13, 17, … |

Both get the **same current pre-step wire once every real episode tick**, act immediately at 0 and repeat their own packet between decisions. One joint world step only after both return. No fabricated, dropped, delayed or duplicated frames. q32 Rust, `FORM_BODY=0`, no spawns, two players, mode/stocks 0, 240 neutral warmup, 10,800 cap. D0 override on both disposable sidecars; preserve native masks and sampler, no search. [phase.c](phase.c) temporarily changes the world-less shim's decision boundary for the first interval only, then restores 4. A committed hold counts decisions; changing the *first* interval necessarily changes the first held packet's duration, subsequent state and sometimes total draws. A measured effect would include this, not isolate steady-state phase alone.

## Reproduce the smoke and fixture

From repo root, one idle CPU (here 10):

```sh
set -eo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
P=native/artifacts/rl/venv/bin/python D=train/research/phase
nice -n15 taskset -c 10 "$P" -B "$D/phase_probe.py" | diff -u "$D/smoke.json" -
nice -n15 taskset -c 10 "$P" -B "$D/design.py" | sha256sum
# 95cda17f8c05fc9a86ee561cc9789cf2d18c210422e0354af883d94b12c3aff7  -
```

- Reuses the pinned [F01](../form_screen/pins.json) world, installed shim, 142B and S2 files, not scores or its schedule. A separate early direct checkpoint tests flags 5, not strength. Both legacy and direct A, both seats, all three rival clocks, same off-panel start. Each of 12 prefixes repeated exactly for 96 ticks. [smoke.json](smoke.json) records `A flags/A seat/B first interval` → `[SHA-256 of pre-step wires and role-ordered packets + counts, final decision counts]`. Another six 32-tick fixtures force B's opening Bow hold for four decisions and a release at tick 15, 16 or 17; no force in ordinary paths. No full game or score.
- Checks decision counts every tick, on-grid row time at D0, masks and actual packets, latch state, previous button runs, finite actor data, and three sampler draws per unforced decision. For each unshifted actor (A on every leg; B on sync), a **separate installed shim** receives the identical wires; require identical packets, decision tuples, masks, observation bytes and 277 logits. This checks against the same implementation lineage, not independent game physics. The default fast-math build failed strict parity (270/277 logits different at first A decision; maximum absolute difference 0.00017548). The temporary `make agent AGENT_EVAL_CPU= AGENT_EVAL_FAST=` build passed; no installed library was replaced.

## Proposed locked comparison, not authorized by this smoke

1. Before scores, designate **one** challenger and its matched control from the same training budget/seed, hash both files and sidecars, runtime, CPU build, all inputs and schedule. No seed shopping, checkpoint choice or substitution after seeing results. S2 rival SHA `fdd5252efd8236cfce95f2d99437fb3175e8032a29a59cd5def0a028ec8f6c0a` throughout. Raw FP32 v4 h512 AR actors only; no search, oracle information or runtime replacement. Repeat integrity checks for the actual pair and a separate terminal fixture before scoring.
2. [design.py](design.py) generates **992 legs**: 124 maps × both A seats × two A policies × sync or one preassigned shift. 31 maps per shift direction × mirrored/asymmetric kit stratum. Four [public kit examples](../transfer_panel/README.md), 31 maps per A kit; mirror means same triple, independently permuted slots. Ordered kits follow roles across seats. World and sampler seeds shared within map, RNG streams indexed by physical seat. No human or held-out match records used. Stop before deciding on a terminal wire. Abort on missing, extra or invalid legs, changed inputs, wire overflow or off-clock action. No partial scores.
3. A win/tie/loss = 1/½/0; equal win bits or timeout = tie. For each map average seats, then compute challenger minus control under sync (`S`) and shift (`P`). Report means of `P`, `S`, and interaction `P−S` in percentage points. Primary diagnostic: interaction; map-paired approximate 95% interval `mean ± 1.96 × sample_sd / √124` across map deltas. Also show shifted and sync intervals descriptively, W/L/D, early/late and kit splits, timeouts, ≥6,960-tick fraction, and contrasts rescored with every ≥6,960-tick game a tie. Do not censor those games. An interaction interval wholly below zero flags dependence; a positive sync mean and negative shifted mean flag a possible reversal. Wide intervals are inconclusive, **not** equivalence. Require a fresh replication before treating a flag as established. Variation across these fixed map/scenario bundles does not measure uncertainty over training seeds, rival families or people.
