# R02 independent readback

Authored without viewing trial output. **Only after `done.json` exists** and the original inputs are still available, from the repository root:

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=native/artifacts/rl/venv/bin/python
nice -n15 taskset -c 8 "$py" -B train/research/replica_audit/test_audit.py  # synthetic; safe before completion
nice -n15 taskset -c 8 "$py" -B train/research/replica_audit/audit.py native/artifacts/rl/rank02
```

No project imports or native execution. Compares the canonical manifest to the retained [R02](../rank_replica/PROTOCOL.md) SHA-256 pin embedded in `audit.py`, hashes all declared inputs, independently reconstructs every PCG64 assignment and U draw, and checks the key, complete paired schedule, zero delay, timing, counters, terminal flags and histories. The receipt and key hashes bind the files together, **not** to an external timestamp or signed run. The ledger does not save per-step returns, raw actions, menus or critic values. It cannot independently prove those, the in-memory prefix checks, blinding, model loading, or runtime fidelity.

Output effects are **fractions**. Uses integer twice-scores, keyed whole maps in the frozen schedule order and common PCG64 bootstrap multiplicities. Compare both `screen` and `stall_guard` to the official scorer. Do not treat a stall caution as a score veto. Do not drop flagged games or change the rule after reading.

Additional diagnostics are descriptive, not new tests. `adverse_overflow_delta` pessimistically assigns losses to every affected candidate game and wins to every affected comparator game. It bounds logged games' contribution, not a different writer. `opponent` and `first_split` sum to the full paired score delta with no exclusions. The latter compares D vs U at the first differing choice while menus are still identical: D retained raw, U retained raw, both took different alternatives, or no divergence. Gains concentrated in `D_raw` would be compatible with avoiding bad overrides; they would not establish successful ranking among alternatives. These are partitions of observed trajectories, **not** causal effects conditional on reaching a trigger. No transfer, live-play, human or training-seed inference.
