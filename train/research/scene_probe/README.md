# Offline first-scene integration · frozen protocol

**[Closed scripted result](RESULTS.md).** The contract below predates the run. This is a separate headless Linux experiment, not a change to `visit_probe`, `first_map`, the game or the live benchmark. A pass would establish that the opt-in changed the active first scene in this private build and the scripted record chain agreed. It cannot establish live cadence, human skill, physical binding or score.

## Fixed contract

One disposable build and model, two complete development visits, one externally pinned joint plan. In both visits `BOPL_LEVEL_SET=3`, `BOPL_FORCE_LEVEL` absent. Only treatment opts into `PROBE_FIRST_MAP=1`; control omits it. Each visit uses one shared archive for its two legs, separate from the other visit. Distinct `synthetic-controls-<UTC>-<random>` visits and four unique sampler seeds, in this order:

| Visit | Bot seat 1 then 2 | Expected first scene | Build index |
|---|---|---|---:|
| control | 143101, 143102 | RL 0, `Assets/Scenes/FFA/Level1.unity` | 6 |
| treatment | 143201, 143202 | RL 3, `Assets/Scenes/FFA/Level4.unity` | 9 |

Fixed 142B EMA, derived D0 sidecar, repeat 4, one scripted keyboard, bot kit 16/28/14 and keyboard kit 4/14/2, stock count 0, one round per leg, world seed 25117179. Sampler seeds differ by design for unambiguous attribution, **not** a controlled comparison of outcomes.

- The [first-map adapter](../first_map/README.md) is installed at the seat builder's `adapt_sources` callback under [visit_probe](../visit_probe/README.md)'s frame build and the legacy latch patch. Require the substituted selection and seat source in the compiler list, the actual first-tick callback and frame-close/abort hooks, `FirstMap.cs` but not the stub harness, and the instrumented updater, HUD and latch. Pair directories link the same run-local `Linux` and `model`; no install.
- The adapter specializes three exact-once literals in reviewed, SHA-checked Python source in private module instances: plan `map`, expected legacy replay level and expected reconciler `log_level`. No evidence, decoded replay, archive, frame flag or reconciler result is rewritten. As in `visit_probe`, the legacy manifest check alone receives a copy with frames off **after** checking the real manifest has frames on. Production checks use the original files.
- Each leg must have the single exact `FIRST_MAP` observation at simulation tick 1 (active scene name, path, build index, current level, opt-in state, singleton bag, force absent) and both authored Q32 spawn positions in order within 1e-5. Startup and final shadow lines must name the planned level. The inherited checks cover actual journal, raw result, frames and replay level; seat, kit, three keyboard samples, packets, latch, full shadow and q32 endpoint. Winner flags are compared for integrity only.
- **Expected reconciler exit 1**, `reconciled: false`, exactly `round 0: frames` per leg, with the production frame verifier refusing only `batch, capture or focus`. Both reports and 14 wrong-plan controls per visit must match. A live-frame pass is a failure here, not an upgrade.

## Procedure for separate review and release

Use the [visit probe preflight and isolation requirements](../visit_probe/README.md#preflight-fail-closed-every-reason-reported-at-once), including CPU **5**, nice 19, assertions, `-B`, CUDA hidden, single threads, no inherited `BOPL_*` or `PROBE_*`, no PAUSE (also here or in `first_map`), idle CPU, disk/RAM floors, per-leg host guard, offline user/network namespaces, no Steam, process-group kill alarm and external service backstop. The synthetic test command below is **not** the release command.

1. `probe_scene.py prepare` under those restrictions: 300 s private build cap. Returns `run` and `plan_sha256`, no launches. Inspect `RUN/plan.json` and both nested plans. Record the joint digest **outside the run** before play. It commits to both ordered visits, source and staged hashes, both plan digests, exact player environments (including PATH), command templates and bounds. Keep the same PATH, uid and gid for all phases.
2. `probe_scene.py legs RUN --plan-sha256 HEX`: reserves both visits once. Each pair has a separate 560 s alarm, at most 240 s per leg, with evaluation inside the pair alarm. Allow for both pairs plus preflight in any external cap. Control must pass before treatment starts. The dispatch checks the actual launch allowlist, order and frozen file hashes before each player call. A pause, drift, timeout or failure after reservation spends the run. No retry, no rescuing a single pair.
3. `probe_scene.py evaluate RUN --plan-sha256 HEX` only on a trusted complete run; it loads the staged q32 library and remakes the legacy verification views. The joint closure binds both exit receipts. As upstream, the markers are local records, not signatures or evidence of when an operator pinned the plan. Hashes do not prove which files Unity actually loaded or cover all bundled game resources.

## Tests from repository root

```sh
taskset -c 6 nice -n19 env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 python3 -B train/research/scene_probe/test_scene.py -v
```

16 synthetic tests with NumPy. Fake seat builder, model, q32, replay decoder and player; real overlay source substitution on synthetic fragments, production archiver, adapted legacy checks, frame verification and reconciler. Includes same-sign wrong spawn coordinates, wrong scene despite matching headers, mismatched raw/replay/frame levels, missing journal decisions and reversed player winners in the second treatment leg, control switching early, wrong environment/namespace, missing tick hook, changed compiler list, pin drift, pause and abort. This does **not** test the actual compilation, runtime callback timing, real selected scene, bridge output, spawn precision, q32 replay on map 3 or whether any leg finishes under the tick and wall caps.
