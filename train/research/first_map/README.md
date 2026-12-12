# First map in a disposable offline seat probe

**Source adapter only.** No launcher, installed patch, Unity build or runtime result. Do not load this helper into a normal game. It targets the private Linux `seat_runtime` probe, not a human match.

## Why the first round differs

`CharacterSelectHandler.cs:130–134` calls `GameSession.Init()` and then loads `Level1` by name. `BOPL_LEVEL_SET` restricts the *later* bag draw (`GameSessionHandler.cs:628`); it doesn't change that first load. `BOPL_FORCE_LEVEL` overrides the getter, so the replay header (`Updater.cs:247`) and bridge (`RlAgent.cs:410`) can agree on a level that is **not the scene loaded**. Never use it here.

`overlay.adapt_sources` substitutes two new source copies in the private compile list. Just after `Init`, the opt-in path sets the level, then loads its build index `6 + level` as in `GameSessionHandler.cs:424`. It leaves the additive winner scene alone. No initial bag draw or RNG call. `SetCurrentLevel` marks the initial zero played; the singleton bag excludes zero unless zero was selected, and reset still yields that singleton. With no opt-in, online or replay playback, the original load runs. The helper rejects malformed opt-in, a forced getter, non-duels, same-team pairs, anything other than one bot, and an unexpected scene count.

One caveat: `GameSession.IsInAbilitySelect()` is exactly `currentLevel != 0`, so it becomes true for a nonzero first map. No C# caller found in the game scripts or bridge; that doesn't rule out serialized callbacks. Leave it unchanged and check startup and controls in a real probe.

## CPU test from repository root

```sh
taskset -c 6 nice -n19 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s train/research/first_map -v
```

Seven tests. The offline .NET 8 Roslyn harness compiles `FirstMap.cs`, actual `GameSession` and `GameLobby`, and extracted selection and tick fragments against stub Unity/player types in temporary storage. It checks all 124 first loads, three subsequent singleton draws each, fallback paths, invalid selections and first-tick witnesses. Python also checks scene order against `EditorBuildSettings.asset`, staged-copy isolation, preservation of frame-close and abort instrumentation, and rejection of missing, duplicate or inconsistent witnesses. Scene loading in the stub is synchronous; this does **not** validate the player build, scene activation, spawning or controls.

## Proposed runtime check (not run)

1. Separate study and private absolute mode-0700 `/tmp/<run>` only. Use `seat.build(tmp, frames=True, adapt_sources=overlay.adapt_sources)` at the seat-build seam, retaining the legacy latch instrumentation and frame-close delay. Compile `FirstMap.cs`, **not** `TestHarness.cs`. Do not change frozen studies. Pin sources, catalogue, build/weights/sidecar hashes, exact launch environments and plan externally before play.
2. Explicitly allowlist `BOPL_LEVEL_SET=3` on all legs. Leave `BOPL_FORCE_LEVEL` unset. First run without `PROBE_FIRST_MAP`: require `overlay.verify_leg(log, treatment=False)` (build 6, Level1). Then run both bot seats separately with `PROBE_FIRST_MAP=1`, requiring `overlay.verify_leg(log, treatment=True)` on each. Level 3 is in `heldout-13` for the 111-map training split, not a human holdout. Use catalogue names, not a `LevelN` formula. Expected treatment line:

   ```text
   FIRST_MAP tick=1 applied=True level=3 build=9 scene=Level4 path=Assets/Scenes/FFA/Level4.unity opt=1 bag=3 forced=False
   ```

The first probe callback must observe `Updater.SimulationTicks == 1`. Require exactly two `SPAWNLOG` lines: P1/team 1/spawn 0 then P2/team 5/spawn 1. Compare x and y to each scene's authored Q32 `teamSpawns` within 1e-5 for float printing. The two maps have the same signs but different positions. Keep control and treatment archives separate; a single leg cannot satisfy visit pairing. Prefer two complete pairs.

3. Use unique planned sessions and sampler seeds, fixed asymmetric kits, `BOPL_DEMOLOG=1`, D0/repeat four, shadow on, no search, the production launch freeze and archive verification, and the isolated network/timeout guards. An exception in Unity need not kill the process. Require clean closure and the single active-scene witness **as well as** matching bridge, journal, frame and replay levels, q32 replay endpoint and full shadow agreement. Check `SPAWNLOG` positions/order, seat swap, synthetic device binding and input packets. The probe fixes the world seed at 25117179, unlike ordinary offline play.
4. `legacy_runtime/smoke.py` requires a level-zero replay and assumes P1.x < 0 < P2.x; `visit_probe/probe.py` fixes map zero in plan and signature. Geometry is tested against both editor scenes. Register a distinct map-specific contract before running; don't relax the existing checks in response to results. Batch capture-clock frames must still fail the live-environment gate. Even a successful probe says nothing about real-time latency, physical controllers, independent opponents or playing strength.
