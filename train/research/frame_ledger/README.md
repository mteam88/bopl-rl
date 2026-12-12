# Active-frame ledger for offline duels

This opt-in stream measures **Unity player-loop cadence**, not display presentation, physical input latency, neural observation age or player strength. The ordinary `RlAgent` results file and its synchronous terminal write are unchanged. The older `timing` frame sample only observes frames that run simulation ticks; do not use its denominator for full cadence.

## Wire contract

- In the **player process**, set `BOPL_AGENT_FRAMES=1` and `BOPL_AGENT_RESULTS` to a fresh session path. One bot, two opposing players, offline only, no replay playback. No ledger object is created by default. The side journal is `BOPL_AGENT_RESULTS` **plus** `.frames.jsonl`; it uses exclusive creation, not append. On an I/O error the stream logs `BOPL_AGENT_FRAMES: disabled` and the game carries on; reject missing or partial data.
- `start` is flushed at round setup, before warmup. Expect a `frames` row on the first Update after terminal, or an `abort` row on interruption (possibly before the first active tick, with no ledger). A crash may leave an unmatched start. Reconcile **all** rows and player-log starts by `(session, round)`, including unmatched, aborted and invalid rounds. Session is the results filename stem without its leading `.session-`. Check `seed` (agent sampling seed), `level`, `agent_index`, totals and uniqueness against the game journal; never join by row position or just by seed.
- `trace` rows are `[Unity frame ID, elapsed Stopwatch units, active simulation ticks, observed bot decisions]`; divide elapsed by `ledger.Frequency` for seconds. The persistent `RlFrameStream` component runs early (`-32000`); interval F is `[Update(F), Update(F+1))`. It counts the whole frame containing the first active tick after warmup, even if shared with warmup, through the terminal frame **inclusive**, including result I/O. It counts zero-tick intervals (not necessarily hitstop) and catch-up frames. There is no per-tick disk I/O. The 65,536-frame buffer is copied, summarized and written after close.
- Require `ledger.Valid`, zero `ledger.Errors`, continuous IDs from `FirstFrame` through `TerminalFrame`, `ClosingFrame` one later, matching tick/decision totals, and one decision per four ticks starting at tick 0. See `errors` for faults. Lost boundaries, nonmonotonic clocks, out-of-order execution, incorrect phase/totals, interruption or overflow can leave partial data; never pool those statistics. `Over60Hz` and `Over30Hz` count intervals **strictly longer** than 1/60 and 1/30 s, not proven dropped presentations. Recompute pooled percentiles from raw intervals.
- **Mechanical validity is not live admission.** Require `batch=false`, `capture=false`, `focused=true` throughout and independently verify D0, seat, replay, search/fallback, termination, player and binary identity. Do not exclude valid slow rounds. A nine-tick diagnostic control can have perfectly valid frame accounting.

## Verification · 2026-12-12

From the repo root on the configured Linux host, using the [seat probe prerequisites](../seat_runtime/README.md):

```sh
taskset -c 8,11 nice -n 15 env CUDA_VISIBLE_DEVICES='' timeout -k 4 100 train/research/frame_ledger/test.sh
taskset -c 8,11 nice -n 15 env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout -k 4 300 native/artifacts/rl/venv/bin/python -B train/research/seat_runtime/probe.py --frames
taskset -c 8,11 nice -n 15 env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout -k 4 190 native/artifacts/rl/venv/bin/python -B train/research/frame_ledger/cadence.py
```

`test.sh` passed **277 assertions** on .NET 8 and compiled the isolated C# 9 ledger against the Linux Unity managed references. The tests cover missing boundaries, interrupted rounds, bad phase, clock, overflow, round isolation, a terminal stall and a real Stopwatch bracket. These are not independent performance trials.

[Regular controls](report.json): **5/5** private headless Mono rounds joined cleanly. Four D0 seat/device legs: 7,720 active ticks, 1,930 decisions, 7,724 shadow comparisons. P2/pad D9 sensitivity control: 7,138 ticks, 1,785 decisions. All five reproduced the native input/encoder trace hashes in the [earlier run](../seat_runtime/report.json), with q32 replay endpoints and winners matching. These are two distinct D0 trajectories plus one D9 control. An additional forced quit at warmup tick 215 emitted only `start` and `abort` (`quit`), no primary result. For `--frames`, only the temporary probe copy delays normal quit by two Update calls to allow close. It leaves a private directory on stderr; recheck trusted data with `--frames --verify DIR`, then remove it.

[Cadence stress](cadence.json): varying the virtual rate 60 → 120 → 30 → 10 → 60 Hz on the P1/pad control produced 1,707 intervals: 150 with no ticks, 1,462 with one, 75 with two and 20 with six; 10 included multiple decisions. Every active tick's bridge frame ID matched an independent post-simulation log, and the 1,732-tick, 433-decision native trace hash still matched the original. This test automatically removes its private directory.

These are **synthetic, batch-mode, capture-clock** runs. MainMenu logged graphics/Steam exceptions before the regular rounds, none logged from round setup onward. No installed build, physical device, Mac, rendered timing, human, or multi-round live session was tested. Real target-platform checks remain necessary.
