# Challenger route: BR01 Step 3 feasibility

Feasibility study only. Nothing here launches, plans or reserves anything, and
no GPU, simulator, participant weights or results directory was read.

## Answer

The unchanged trainer can request the intended route: initialize the challenger
at B, then load both frozen banks from an assigned zero-delay defender at
192 workers, `historical_every=1`, before the first rollout. This was tested
against a modelled binding, not the repaired FP32 device build. It needs a Python wrapper at the seam DC01 already uses in production
(`native_selfplay.CheckedBackend`), not a new flag or a new binary.

What is not yet shown is the device half: a bank load from a file other than
the step-zero snapshot has never been run on a GPU in training. That is one
short canary (below).

## Route

`route.run(t, a, defender, parent_sha, defender_sha)`:

- `--init-weights` stays pinned B. The command is the existing response
  command with a new seed and table. No init change.
- The trainer's two step-zero calls `load_frozen_bank(bank, initial)`
  (`train/train.py:1663`) are passed down as `load_frozen_bank(bank, defender)`.
  The layers below read the sidecar of the path they are given, so the
  defender's own clock, action flags and writer are installed with its bytes.
- This happens before the pool exists, before the post-routing reset and before
  the bootstrap rollout. The learner never meets B in a bank.
- `defender=None` is the B arm: the banks keep the step-zero snapshot. With a
  different seed and table this is the ordinary response command, watched.
- The pool is left naming the snapshot. Any later bank load, pool snapshot,
  pick or pending swap raises.

## What the offline test shows

`test_route.py` drives the real `train.main()`, argument parser, checkpoint
writer, pool and backend stack against a modelled binding that records which
bytes and which host tables were in force at every rollout. B and G are
synthetic checkpoints written by the production writer (nine-tick and
zero-delay sidecars). Ten cases, all passing:

| Case | Result |
|---|---|
| Redirect, overlapped and serial | Learner loads B; both banks hold G before reset; all rollouts face G; tables `[1,1]/[1,1]/[0,0]` |
| B arm | Event trace identical to the unwrapped response command |
| Same-bytes redirect (start at G, banks to G's file) | Event trace and final weights identical to the ordinary run |
| Trainer outputs | Redirected and ordinary runs write the same config, pool state, sidecars and metrics apart from wall-clock fields. They cannot identify the defender |
| B by its pinned file | Delay table `[0,0]`: the bank plays at nine ticks. Refused by the wrapper |
| Sidecar-less copy | Right bytes, tables `[1,1]/[0,0]/[0,0]`. Refused |
| Wrong bytes, short or missing file | Refused before any rollout |
| Relabelling the pool to the defender | `KeyError` at the first credited update; with a ledger row the bank goes stale and B is reloaded |
| Silent native load fault | Clean witness, wrong exposure, on a binding without readback; caught at load with readback |
| League route, no wrapper | First rollouts face B: 3 when overlapped, 2 serial, all of them if alignment is never granted |

The model is not the device. It proves call order, paths, sidecar handling,
table encodings as written in `binding.c`, and pool behaviour. It proves
nothing about packed actor caches or device copies.

## Pitfalls

1. **Clock.** Loading B by its pinned path installs "inherit", which is the
   environment's nine-tick ring. The B defender must be the step-zero snapshot.
2. **Pool label.** Do not write the defender into `cur_opp_path`. The run's own
   files will therefore say `self@0` for every arm. Defender identity must come
   from the wrapper witness and the canary, never from trainer outputs, and the
   existing `response.run.receipt` would pass a redirected run unchanged.
3. **Silent loads.** On the training build the native load returns nothing and
   does not check the device copy. `CheckedBackend` only checks file size.
4. **League route.** `--opponents <G> --bank-groups league,league` needs no
   wrapper but is not the stated design: at least 49,152 learner decisions
   against B (73,728 overlapped), more until every environment of a bank has
   started a new match.
5. **Table.** `response.run.lineups` only knows the two D01 seeds. Step 3 needs
   its own generator; that is outside routing.

## Evidence available

| Evidence | Training build (`response_debug01`) | Exposure build |
|---|---|---|
| Load calls, file hashes before and after | yes | yes |
| Host tables for delay, flags, writer, at reset and every rollout | yes, true readback of what the environment consults | yes |
| Master bank bytes on the device | no | yes, `frozen_bank_bytes`, between rollouts |
| Packed weights the actor actually runs | behaviour only | behaviour only |

The two builds are different binaries. R, G and DC01 trained on the first.

## Smallest decisive canary (not run)

Fresh processes, one seed and table, one update each, training build:

- `X`, `X'`: start at G, ordinary. Sets the run-to-run noise floor.
- `Y`: start at G, banks redirected to G's file. Must equal `X` wherever `X`
  equals `X'`: the redirect delivers the same packed weights as the proven path.
- `W`: start at B, ordinary. `Z`: start at B, banks redirected to G. `Z` must
  differ from `W`: the banks are live and the comparison is sensitive.

Compare dealt layouts, counters and the post-update checkpoint hash. If `X`
and `X'` differ at that level, fall back to the first-decision row read in
`bank_route/route.py` (foe applied action equal between `Z` and `X`, own action
equal between `Z` and `W`). Optional bridge: `Z` once on the exposure build,
requiring the device hash to equal G at load and after the update.

## Open

- Run-to-run bit equality over a full update at 192 workers is assumed from
  one-rollout results at 128 workers on the other build.
- Whether to train challengers on the build without readback (matched to R and
  G) or the one with it (a different binary) is a design call, not a routing one.
- `route.tables` (`in_dll`) is replaced by the model in the test. The same call
  is what DC01 ran in production.

## Run

From the repository root:

    taskset -c 6 nice -n19 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 python3 -B train/research/challenger_route/test_route.py -v

About four seconds. All ten tests also passed with the artifact venv, single-threaded and CUDA hidden.
A `.modelled-*` folder appears here during the run and is removed: the trainer
refuses a binding path outside the repository.
