# CL01 — swap-credit CPU oracle

**After a successful pending load, exclude exactly the first subsequent terminal
on each worker of that bank from the pool record. Do this even when reloading the
same path.** Don't exclude an entire rollout, all matches from a worker in that
rollout, or one match per bank. Don't discard these games from global counts.

Run from the repository root (Linux, C compiler, GNU patch, installed PufferLib
headers; temporary build only, no Python dependencies):

```sh
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  taskset -c 7 nice -n19 python3 -B train/research/swap_credit/test_credit.py -v
```

## What the seven tests check

* The vector starts after tagging **and** `c_reset`: all 64 self-play workers
  (even indices), 32 bank 0 workers (1 mod 4) and 32 bank 1 workers (3 mod 4)
  are aligned. In a separate routing check with fallback nine and repeat four,
  both learner and bank codes 1 decode to zero. Clearing either code restores
  nine only on its seats. The fake terminal tests have no ring buffers and
  run with fallback zero; they do not verify observation freshness. Both
  physical learner seats are exercised on each bank.
* `native_selfplay.credit` applies the old window before `step`. With both banks
  on `base` and pending draws `other`, `base`, respectively, the latter calls
  load then `count_aligned(tag,1)` twice. Tags are bank index + 1. Each bank's
  counters reset, **not** the path ledger. Reads with reset=0 are non-destructive.
  A partial 31/32 leaves that bank pending while the other can swap.
* The first finish on each affected worker is excluded from `hist_*` and
  `credit` only. Native autoreset re-arms that worker immediately. Empty windows,
  nonterminal decisions, finishes on other workers and resets on other tags do
  not re-arm it. For multiple finishes between two log reads, the second and
  later finishes count. The staggered `W,L,M,T` on worker 1 and `T,W` on worker
  3 give bank W/L/D = `0/1/2` and `1/0/0` respectively. The randomized comparison
  covers 100 irregular windows and additional tag-specific flag resets.
* One finish per worker before the two loads, then one per worker after, then
  one on each historical worker gives **64, 0, 64** new pool games. The middle
  window has 128 matches, `env/n=256`, 192 learner episodes, 64 historical
  episodes, and no per-bank keys. Exactly 32 games per loaded bank are skipped
  **if** all its workers finish before end of collection; otherwise subtract
  only the number of distinct workers that finished after the reset.

## Denominators and timing

For self matches `S`, historical matches `H`, nonscripted two-player play:

* `env/n = 2*(S+H)` counts physical player terminals, **not** learner rows,
  padded bank slots, matches or trained decisions. `counters.matches` counts
  `S+H`; `counters.telemetry[BOPL_EPISODES]` counts `2*S+H` cumulatively.
* `static_vec_log` returns no env fields when `n=0`; otherwise it clears the
  logs and reports float32 sums divided by `n`, except `n` itself. Multiply
  `learner_episodes`, `historical_episodes` by `n` to recover `2*S+H`, `H`.
  `historical_wins` likewise includes skipped learner wins. If a bank has no
  credited games its three keys are absent. For each bank multiply `hist_n`,
  `hist_score`, `hist_decided` by `n` and round separately (production also
  clamps). These give games, **wins only**, and wins+losses. Draws = games −
  decided. The PFSP score gives draws half, independent of reward.
* `M` is both winner bits on different teams; `T` is truncated. Both are draws.
  Edge case `X` (neither bit, not truncated): `bopl_decided` is true, so this
  counts as a **pool loss**, unlike `eval/gpu_eval.c`'s neither-won draw. The
  diagnostic does not establish if or how often this occurs in real play.
* For a normal overlapping run `train.py` finishes collection before `_C.log`,
  `credit`, `step`, then increments `update_index`. If a swap is finalized at
  update 601 (zero-based 600) with rollout 602 collected, include that window
  under the old bank. Exclusions begin in collected rollout **603**, not 602.
  This is conditional on that schedule, not a measured swap time. At the last
  update there may be no fresh collection. A layout `matches` delta `m` for
  a worker measures autoresets between snapshots, not W/L/D. Carry an exclusion
  bit across `m=0`; if set and `m>0`, credit `m-1` then clear it. At bootstrap
  the initial reset itself is not a terminal. Layout counts alone cannot tell
  which of several outcomes was first.

## Scope

`oracle.c` includes the real `train/binding.c` and hence `bopl_puffer.h` and
`vecenv.h`. The test applies only the checked-in vecenv patch to a temporary
copy of the installed dependency header, with zero fuzz. CPU-only setup wires
slots and a host lookup token by hand. Real `bopl_vec_count_aligned`,
`bopl_step_clear`, `bopl_step_finish_from`, `c_reset`, `static_vec_log`, and
`my_log` run; the simulator ABI returns a fixed empty initial state and the
schedule supplies terminal flags. The test compiles selected production Python
functions directly from their AST without importing the trainer or PufferLib.
It exercises **already pending** swaps with a recording load callback, not
sampling, weight files, device exposure, collector synchronization, real
rollout durations, policy behavior or human play. No scripted banks, teams,
per-opponent score window, spare world or manual mid-match resets are modeled.
