# Is the bootstrap replay an input? · 2026-12-12

**No file access in this probe.** This removes one objection to testing a [prospective scratch founder](../proposals/CLEAN_LINEAGE.md), not an objection to treating the old models as development-only. No trainer, policy, real replay, human or interactive game was involved.

[Trainer setup](../../train.py#L1089) assigns the `movement.rep` path even for Rust. [World creation](../../bopl_puffer.h#L1413) supplies it to the [C wrapper](../../../sim/abi/bopl_rl.c#L458), which requires an absolute path. The [in-process Rust entry point](../../../native/src/rollout/abi.rs#L106) ignores `_replay`. Testing the behavior matters because the installed library need not be a rebuild of today's source.

## Measurement

[Harness](bootstrap.py) linked [one probe](bootstrap.c) twice, once with the private exposure build's C object, once with freshly compiled repository C. Both used the **same** installed training Rust library. In each build, two fresh processes passed an absent or malformed absolute path. Two more deliberately opened the same paths to calibrate detection. All eight first rejected a relative path. Per process: one world handle, 124 map resets, seed 37, warmup 240, FORM_BODY on, pickups off, reset plus eight neutral four-tick advances per map. No policy observation clock tested.

- All four measurements had 10 file calls each including exec, a control read and the library open; no bootstrap lookup. All four calibrations added one open (two ENOENT, two successes); all four were rejected when parsed as measurements.
- All eight streams were identical (3,457,584 bytes each). Independent decoding counted 1,116 records, 124 distinct spawn pairs, 17,316 entity rows and zero events per stream. Map index and seed come from loop order and configuration, not decoded state. A separate check matched the individual syscall sequences and 1,000 successful task exits, not just the counts.
- [Report](report.json) SHA-256 `1d009a611fd0f8892674a041723a4826a8863b535208a0be2fc3b42565d0fa9f`. Raw bytes retained locally in `native/artifacts/rl/clean-bootstrap01/`; the [post-run inventory](SHA256SUMS) also hashes the two executables. The original trace paths refer to the private temporary run directory. Neither the inventory nor report authenticates execution. This says nothing about later phases, compiled-in data, other backends, past jobs, real trainer reads or human eligibility.

From repo root, check the preserved bytes and run synthetic regressions:

```sh
(cd native/artifacts/rl/clean-bootstrap01 && sha256sum -c ../../../../train/research/clean_lineage/SHA256SUMS)
python3 -B train/research/clean_lineage/test_bootstrap.py -v
```

For a fresh diagnostic on this host only, use a clean shell without BOPL overrides, `CUDA_VISIBLE_DEVICES='' taskset -c 8 nice -n19 native/artifacts/rl/venv/bin/python -B train/research/clean_lineage/bootstrap.py`. Writes a new private temporary directory. The parser deliberately depends on the local Linux file-syscall dialect and thread count; an unfamiliar trace is not a negative result. Do not overwrite the original evidence.
