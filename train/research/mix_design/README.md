# F/M · match learner work, not games

**Prospective CPU design only.** See the [paired assignment and decision rule](../mix_panel/README.md). No reservation, authorization, device check or result. Consider only after verified BR01 supports a mix review. F and M start at the same 142B EMA, restart the optimizer, retain the response reward and schedule, use the same 111 training maps and deal both physical triples independently with replacement from `all-1` (35 IDs). Both seats use **zero added observation delay**, repeat four. The ring capacity of nine is not a request for nine ticks: learner CLI zero encodes as one, and both bank delay entries must read one. Use the D0 step-zero snapshot for frozen B, not the original D9 sidecar.

Why not reuse G's table? In self-play both kit columns train the learner, and there is no historical seat draw to randomize the learner-first column. One third of M's learner work would move to the old defender column, confounding opponent changes with kit support and physical seat. Use the same pool for both arms; no learner-first, pin, forced mirror or deduplication. For the same seed and first 128 worker indices, map, world seed and physical kits match by **draw ordinal**, not by realized game, time or role.

| Full job | F: all vs frozen B | M: half the workers self-play |
|---|---:|---:|
| Workers / historical every | 192 / 1 | 128 / 2 |
| Self / historical per bank (two banks) | 0 / 96 | 64 / 32 |
| Learner decisions | 245,760,000 | 245,760,000 |
| Of which self-play | 0 | 163,840,000 |
| Frozen decisions | 245,760,000 | 81,920,000 |
| Physical / including padding | 491,520,000 / 737,280,000 | 327,680,000 / 409,600,000 |

Four buffers × 48 learner rows × horizon 128 = 24,576 learner decisions per update, 10,000 updates. The excluded short configuration uses 100 updates and the full schedule. The next float32 above the learner fraction times the padded batch divided by 12,288 truncates to two minibatches in both arms. This does **not** match games, independent worlds, prioritized samples, free-action normalization or wall time. M−F compares two executable recipes, not an isolated causal effect of opponent identity.

## Checks and integration requirements

Run `native/artifacts/rl/venv/bin/python -B train/research/mix_design/test_design.py -v` from root, single-threaded, CUDA hidden, `NVIDIA_TF32_OVERRIDE=0`, no BOPL variables. Requires the local private FP32 overlay and closed D01 reference config. `resolve.py` intercepts the real config write in a temporary directory, stubs CUDA initialization and forbids trainer creation; 73413 is a parser fixture only. Compare the entire predicted config and serialized style. Check the actual Python vector permutation and 81,920 draws against the C header oracle (two fixture seeds, both geometries, 128 draws per worker), including missing-bank-override negative control. Neither this nor synthetic boundary replay verifies GPU behavior.

- Instantiate `deals.Audit` before reserving a seed. At the routed reset and after **each rollout**, use `record` with raw counters and live host tables. Observe and serialize the *same* enriched record, including the integer terminal count from telemetry slot 12. Do not copy the DC01 raw-count callback. Consume exactly updates + 1 boundaries with the arm's own width. Reconstruct physical kits, seats, maps and route; distinguish boundary-witnessed from intervening reconstructed completions. The world seed is predicted, not read back. A worker cannot go 2,700 decisions without a reset. Full runs require every map and both learner seats per bank.
- A self-play game counts once as a match but twice as a learner terminal. Require `learner_terminals = matches + self_completed` at every boundary. At **closure** pass ordered `bank.hist_n` and the initial snapshot's ledger games to `finish` and CPU `replay`; their sum and ledger total must equal `matches − self_completed`, not all games. Do not compare intermediate pool credits with optimizer steps under overlap.
- Independent review exercised the native counter updates on synthetic terminal schedules and replayed 101 boundaries per arm. This supports the terminal/credit arithmetic, not actual device routing. Under overlap, check pool credits against collected rollout `min(update+1, updates)` for one-based optimizer updates. Require empty native lineup and custom weight tables on both arms.
- [Worker hooks and receipts](../mix_run/README.md) have synthetic coverage only. Still needed: immutable release pins and independent review, true device canaries for both geometries, exact parity gates and a complete paired evaluation. No selection from partial runs. A fresh adaptive challenge remains necessary before scaling; even positive simulator evidence cannot establish human strength.
