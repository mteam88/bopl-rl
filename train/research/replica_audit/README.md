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

## Closed 2026-12-12 · ranking replicated, stall caution

[Official](readback.json) and [independent reconstruction](independent.json) agree exactly on all contrasts and common counters. Training Rust build `26d86e6a…`, FORM_BODY on. Under D0 on 124 maps, 992 games per arm, the 142B EMA scored **59.93% ranked (D), 54.13% raw (R), 37.15% uniform (U)**. D improved 174, tied 704 and worsened 114 results vs R. Whole-map bootstrap, percentage points:

|Contrast|Score [95%]|Cutoff as draw|Late rate|Timeout rate|Adverse overflow score|
|---|---:|---:|---:|---:|---:|
|D−R|+5.80 [2.72,8.82]|+2.42|−5.14|+.20|+5.49|
|D−U|+22.78 [19.66,25.91]|+18.35|+10.79|+.40|+22.28|
|U−R|−16.99 [−20.21,−13.76]|−15.93|−15.93|−.20|−17.09|

Both primary tests pass. D reaches 6,960 ticks less often than R but more often than U (upper bound +13.21 pp vs U); U loses much more often. The D−R cutoff interval crosses zero [−.10,+4.89]; only its point sign was required. Versus R the generalist track improved +4.64 (+.60 at cutoff), stress +6.96 (+4.23). Generalist seat split −.81/+10.08 warns against assuming seat invariance. D still scores only 49.09% against specialists. No new attempt or selection by track.

D−U's first divergent action partitions +22.78 into +8.97 pp D kept raw (289 games), +4.23 U kept raw (162), +9.58 both took different alternatives (318), zero identical (223). Not all gain is in raw retention; later choices differ too. U overrides 74.97% and D 53.40% of **different** triggered roots. In particular, beating U without beating R would be weak evidence. This is a reason to test what the actor can learn from ranked decisions, **not** to ship perfect-state search or relax information constraints.
