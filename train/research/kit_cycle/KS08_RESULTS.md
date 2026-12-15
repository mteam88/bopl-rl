# KS08 · Broader Roll practice reached all six slot orders

The change added **45 combinations of learner order and opposing ability ID and removed 10** across the 72 random Roll assignments. Every order reached more distinct IDs. Coverage played 2,163 fewer random Roll games than mixed at the same learner budget. [KC14](KC14.md) tests whether this change helps in fresh games. No score or strength conclusion follows from these counts.

[Training protocol](KS08.md) · [Reconstructed exposure](ks08_exposure.json)

## Random Roll practice

Read each row as mixed → coverage. The two fixed counter triples are excluded from these counts. A gain means an opposing ability appeared in the 12 random rows for that order only in coverage. A loss means it appeared only in mixed. An ID may appear in other orders, counters or previous training.

| Learner order | Distinct IDs | Gained / lost | Completed games | Witnessed at a boundary |
|---|---:|---:|---:|---:|
| Roll / Beam / Platform | 22 → 27 | 7 / 2 | 53,369 → 53,010 | 48,870 → 49,000 |
| Roll / Platform / Beam | 23 → 29 | 7 / 1 | 53,057 → 52,766 | 49,091 → 49,802 |
| Beam / Roll / Platform | 21 → 28 | 10 / 3 | 53,228 → 52,491 | 50,661 → 49,637 |
| Beam / Platform / Roll | 27 → 31 | 6 / 2 | 53,127 → 52,781 | 49,986 → 49,572 |
| Platform / Roll / Beam | 22 → 29 | 8 / 1 | 53,518 → 53,436 | 49,599 → 50,162 |
| Platform / Beam / Roll | 22 → 28 | 7 / 1 | 53,704 → 53,356 | 51,323 → 49,765 |
| Total across orders | 137 → 172 | 45 / 10 | 320,003 → 317,840 | 299,530 → 297,938 |

Coverage played 132,362 games on the 30 rows containing a gained ID. Mixed played 44,377 on the 10 rows containing a lost ID. The counter rows stayed fixed, with 106,816 → 106,111 games. Of 256 assignments, only 33 learner permutations changed. All opposing triples stayed fixed by row. The [reset reconstruction](order_counts.py) accounts for completed games missed between successive 128-decision observations. Conservative Roll decision bounds overlap at 267,844,864–333,148,800 for mixed and 270,005,248–334,950,784 for coverage.

## Training checks

Seed 156731, BR01 broad 27579 founder, 28,000 updates, 688,128,000 learner decisions, 1,376,256,000 physical and 2,064,384,000 padded steps per job. Both banks loaded the founder at step zero and recorded no swaps. Bank history and the host ledger agree. No separate device readback. Every assigned row and learner seat was observed.

| Job | Games | Witnessed | Reconstructed only | Min witnessed per row and seat | Dropped entity candidates / total |
|---|---:|---:|---:|---:|---:|
| Mixed | 1,141,048 | 1,020,104 | 120,944 | 1,298 | 1,569 / 1,365,819,974 |
| Ordinary | 664,660 | 630,810 | 33,850 | 827 | 711 / 885,910,737 |
| Coverage | 1,133,483 | 1,013,683 | 119,800 | 1,286 | 1,357 / 1,383,202,655 |

The four set overflow counters were zero for each endpoint. The separate [entity counters](../../bopl_puffer.h#L537) above record actual drops. Independent readers matched 16,128,576 worker boundaries, three exposure matrices, all 84,003 count records, 843 metrics records, logs, six checkpoints with sidecars, pool states and both banks. Distinct finite endpoints, finite optimizer files with final scalar 56,000. The seal binds the optimizer paths. The exposure report records the file hashes observed after closure.

[Lanctot et al.](https://arxiv.org/abs/1711.00832) and [OpenSpiel](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/psro_v2/rl_oracle.py#L175-L207) vary opponent policies. Here only learner orders changed against the same fixed policy. The [Faynt release](https://x.com/coatol5/status/2110093868658205184) and [paper](https://arxiv.org/abs/2610.02144) cover many characters with one checkpoint, with different delays in part of that comparison. These are separate settings. Keep both seats at D0 repeat four and evaluate the policy directly.

## Closure

Release a422c87b, bopl-ks08 invocation `2fbde222c9e84a5a813848a898dba669`, Dec 14 2026 17:43:59–20:53:16 ET. Both registered CPU checks passed. Reproduce from the repository root in the artifact venv with CUDA hidden, TF32 disabled, one thread and no BOPL variables.

```sh
k=train/research/kit_cycle
P=0b582baa11c8b0780a05f5d5df7a0d9efc49d2f2ac060592ebd9e74f3ff374a6
T=5815e1eaa4e7a8b165c6c139f54a46f4dfe2258d21192ec406d5b629ce3bd343
python -B "$k/ks08.py" verify "$P" "$T"
python -B "$k/ks08_counts.py" "$P" "$T" | cmp - "$k/ks08_exposure.json"
```

- Allocation SHA-256 `bf855d864674e194830fd851aaf18c71020abd1c47f20b2dba8042b60bbf6e3e`
- Exposure SHA-256 `0c99bc837461ea44fc3cab5cfc5bb167a5affde2abe62299b76fc5d4f9dbe05a`
