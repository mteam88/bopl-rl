# BR01 six-unit replication: offline second implementations

This is **not Step 0**, a runner or part of the frozen launcher. It imports only the standard library, NumPy and its own assignment code. The panel scripts never read a simulator, model, training directory, canary or prior outcomes. The separate training oracle reads the closed training artifacts including checkpoints, never panel results. It does not create or modify study files.

## Safe before closure

From the repository root on the research host:

```bash
source /tmp/bopl-os-1pGeHe/cpu8
taskset -c 7 nice -n19 "$P" -B train/research/br_oracle/assignment.py
taskset -c 7 nice -n19 "$P" -B train/research/br_oracle/test_verify.py -v
```

The first command reconstructs the prospective schedule from the draw rule and 21 transcribed kits. The second builds an isolated synthetic archive under this directory and cleans it up. It substitutes a synthetic spec digest only in the test process. Its 95,232 fake outcomes have closed-form expectations, including nonconstant seed effects, one-seat gains, the matched subset and an opposite lineage effect. No official modules are used even in tests. If the temporary helper expires, use the project venv with CUDA hidden, user site and bytecode off, TF32 disabled and numerical thread counts set to one.

## Training only, after the corresponding closure

The training verifier independently regenerates assignments, maps, seat and bank routing, reconstructs every reset from per-worker traces and cross-checks clocks, credits, optimizer state and finite endpoint motion. Run `canary` for the already pinned 100-update control. For all six jobs together, require successful service exit and record the closure digest externally first. With the CPU environment above:

```bash
taskset -c 7 nice -n19 "$P" -B train/research/br_oracle/training.py full \
  --closure-sha256 "${BR01_CLOSURE_SHA256:?}"
```

This supplements rather than replaces the official CPU `verify`: it checks 20 source hashes directly but relies on pins for the Step 0 plan and summary. Boundary observations are not per-decision checks; resets between boundaries are inferred. Host settings, load paths and weight bytes cannot establish what the device actually used. Telemetry can miss overflows between observations. Neither implementation repeats training.

## Panel only, after successful closure and official CPU verification

Use the summary SHA-256 **recorded outside the run**. Never mint the expected value by hashing the archive about to be checked. Also pass the SHA-256 of the original successful training `verify --pin TRAINING` canonical stdout (the six-seed endpoint object including its final newline, no logs). This second digest is optional if unavailable; `endpoints_externally_bound` is false without it. It is **not** the training pin or the hash of `complete.json`.

```bash
source /tmp/bopl-os-1pGeHe/cpu8
taskset -c 7 nice -n19 "$P" -B train/research/br_oracle/verify.py \
  --summary-sha256 "${EXTERNAL_SUMMARY_SHA256:?}" \
  --endpoints-sha256 "${EXTERNAL_ENDPOINTS_SHA256:?}"
```

The CLI has no folder or registration override. It reads only `native/artifacts/rl/br01/panel/` and checks the external summary digest before parsing it or reading any other study file. Nonzero exit means **not verified**; do not use a partial panel. Success prints a compact JSON report only after exact reproduction of the entire canonical summary, including counts, openings, per-seed deltas and all checks.

## What is independent in the panel check

- Draw unit seeds from the first six distinct 256-wide blocks. Reconstruct 28 parity and 384 scored schedules, both seat conventions, map shuffles, kit draws, writer routing and the 36-byte little-endian task records. The combined digest must match `0b6a4483728b2c854cf9f2c2d3470d85625563f6a4f9f90a73a127209cd220e0`.
- Follow summary → receipt → allocation → pinned panel spec. Check trainer pin, historical identities, 11 paths and unique weight digests, all parity records (2–64 steps per seat as in the gate), exact batch inventory, file digests, task order, seat and actor assignment, terminal/draw and repeat-four accounting. Rebuild block receipts, role-ordered world IDs and the compact stream digest. Check the files again before returning.
- Store signed half-points relative to a draw in a tensor indexed by unit, block, rival, pilot, map and physical seat. Reduce separate slices, using exact fractions until reporting or computing the t bounds. K2/R2 get all 12 blocks; lineage and matched foreign use only 0,1,6,7. Check the six-unit test, rival guards, late recoding, practical margin and review flag under the [amended contract](../br_panel/README.md).

## What a panel match cannot establish

This checks recorded simulator evidence, not whether the games actually happened as reported. No weight bytes or training exposures are reverified; the declared historical pairs are anchored by the panel pin and the six new pairs can be tied to an external training-verifier digest. The upstream source and reservation inventories are covered by that pin, not independently enumerated. The raw rows omit writer bits and delivered delay: reconstructed D0 payloads, receipt constants and repeat-four counters are **not** packet-level timing proof. Pilot receipts are not GPU replays. Unscored telemetry (e.g. death credit) is covered by file hashes but not interpreted. Hashes do not prove authorization, freeze time, authenticity or absence of omitted attempts. No inference about humans or permission to promote, scale or launch follows from a match.
