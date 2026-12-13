# FM01 · twelve training jobs verified, no evaluation yet

**Training evidence only.** The mixed recipe processed 20.1% more learner decisions per second on this host. It also lost more entity rows in the learner in all six pairs. Neither observation says whether M plays better. Keep every endpoint and the frozen [panel rule](../mix_panel/README.md) unchanged. No release here.

Both recipes restart from the same 142B EMA, D0 both seats, repeat four, FP32. The learner uses random triples with replacement, 111 maps and the same schedule. Six matched seeds × 245,760,000 learner decisions per arm. F always faces frozen B; M devotes two thirds of learner decisions to self-play. Neither opponent bytes in device memory nor live input delay are observed directly.

| Full jobs only | F | M |
|---|---:|---:|
| Learner decisions | 1,474,560,000 | 1,474,560,000 |
| Of which self-play | 0 | 983,040,000 |
| Physical decisions | 2,949,120,000 | 1,966,080,000 |
| Including padding | 4,423,680,000 | 2,457,600,000 |
| Matches vs B | 1,398,981 | 460,181 |
| Self-play matches | 0 | 469,319 |
| Total matches | 1,398,981 | 929,500 |
| Boundary-witnessed / reconstructed only | 1,324,679 / 74,302 | 879,909 / 49,591 |
| Learner terminals | 1,398,981 | 1,398,819 |
| Summed trainer elapsed, seconds | 8,179.25 | 6,811.04 |
| Of which training clock, seconds | 8,167.29 | 6,799.22 |
| Learner decisions / training second | 180,545 | 216,872 |

Throughput is total work divided by summed training time, not an average of rates or a dedicated-machine benchmark. M was faster in each pair. The supervisor took 4h17m17.663s wall including checks and handoffs; QM01 shared the host for part of the run. Self-play credits both learners but no historical bank. The nearly equal terminal counts mask a difference of 469,481 completed matches. Episodes, batch correlation, seat distribution, padding and wall time are **not** controlled individually.

## A difference in the tail, not higher average demand

Only the last of two minibatches per update is observed: 60,000 minibatches × 12,288 sampled slots per arm. [Packing](../row_budget/README.md) keeps at most 18 entity rows **on average within a minibatch**, not per state.

| Observed learner minibatches | F | M |
|---|---:|---:|
| Mean rows requested per slot | 14.179 | 14.140 |
| 99.9th percentile of batch means | 17.403 | 18.004 |
| Batches exceeding capacity | 9 | 61 |
| Entity rows dropped / largest single excess | 42,232 / 11,892 | 388,540 / 25,713 |
| Affected sampled slots, bounds of 737,280,000 | 884–34,064 | 8,125–274,210 |

Percentiles use nearest rank; no extrapolation to the other 60,000 minibatches per arm. Slot bounds are not counts of unique states. This is distinct from the [q32 observation cap](../qm_read/RESULTS.md). The difference does not establish a cause, a performance effect or a reason to drop a seed. Before scaling either recipe, measure all minibatches and verify full-row training against saved overflow cases, including matched throughput and memory.

## Audit trail

- Source 1ab18f24, full-only release 7e557787, service bopl-fm01-training invocation f12fb986e4084a9f89140f4a45002017, 2026-12-12 21:08:51 to Dec 13 01:26:08 ET. T (complete.json) 0405733451b4c01356b1cdf86d8fb2f9c8fde49fcbb9059928eae79592e6ccad. TA, C, CA and TRAIN in [ledger](../../../STATUS.md).
- [Official verify](../mix_run/README.md), 204.103s: [12 raw endpoint and sidecar identities](endpoints.json), SHA-256 412c3e4f6c9df01b60534a3b529971859533cffb3b66456e3bca49581222463d. [Independent full verifier](../mix_oracle/README.md), 12.536s: [reconstruction](training.json), SHA-256 80faee583f2334abcd3329ec6cde3b6dea532342af3cd1bb9995ba2e2e655692. All identities agree. A third standalone check rebuilt all 19,201,920 worker records and reconciled 120,012 boundary counter rows, 1,212 sparse metrics rows, credits, optimizer and packing. No panel data.
- After both verifiers, reproduce the [descriptive totals](report.json) with CUDA hidden from repo root: `python3 -B train/research/mix_read/read.py | diff -u train/research/mix_read/report.json -`. Percentile keys are thousandths. These computations use only the sealed output identities, reconstruction, closure, individual receipts and packing traces; not a substitute for the two verifiers.

## Interpretation check · Dec 13

Rechecked the [Global PSRO abstract](https://arxiv.org/abs/2605.28273), [OpenSpiel's player-index fix](https://github.com/google-deepmind/open_spiel/commit/318c136c6cee3ab5b4041234dabdef92606cc741) and the [Puffer maintainer's X caveat](https://x.com/jsuarez/status/2125635698032259297). The paper addresses population quality, not a single deployable checkpoint. The patch distinguishes policies indexed per player from a list of joint policies; it is not a finding about this trainer. For a future crossed challenge, audit ordered attacker and defender identities per cell and both physical seats, not just membership in the roster. Neither training progress nor fixed-opponent performance establishes resistance to a newly trained challenger.
