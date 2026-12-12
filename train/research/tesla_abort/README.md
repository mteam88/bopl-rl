# H01 sampled-step abort — 2026-12-12 09:58 ET

**High-confidence immediate cause: registration of a Tesla line that was never instantiated.** A node can be connected as someone else's endpoint without owning a line. Its default `line_appended=0` looks due, and both default extents are zero. The prior gameplay sequence and why the retired link survived are **not established**. This is not a replay or an assessment of policy strength.

## Evidence and reproduction

`native/artifacts/rl/horizon01/legacy_12632.log:347–350` reports thread 3814704, `native/src/fixed.rs:804` (`Div`), `DivisionByZero`, no trace and no crash replay. The catch/encode path is `native/src/rollout/abi.rs:15–54`. `train/research/renewable.sh:8` disables recording; `native/src/rollout/mod.rs:6747,7807,9107,9153` skip recording even after many ticks. The empty replay does **not** imply an abort at startup.

From the repo root on the original host, `python3 train/research/tesla_abort/check_core.py` (Python 3.11+, zstd) verifies the compressed SHA-256, streams the relevant ELF segments of PID 3814411's private systemd core, checks the world error and vector bounds, and prints only the relevant fields. **Do not publish or commit the core**; systemd may expire it. The hardcoded virtual addresses and layout apply only to this specimen. Verified extraction:

- Reset: seed 1756316966, map 76, two players, three slots, stocks/mode 0, warmup 240, limit 10800. Kits `[25,27,10]` / `[23,6,24]` (P2 Tesla/Blink/Mine). Counters 1150 total, 910 elapsed.
- Chain 2 → 1 → 0. Node 0 inactive, still points back to 1. Nodes 1 and 2 active, connected, not carried; neither has a registered line entity. Node 1 base/appended **0/0**, extents **(0,0)**. Node 2 base/appended **85/1150**, extents **(4.090982907546046,0.75)**.
- Reapplying the Tesla collection and sort to those fields gives node 1 first (100000000), then node 2 (100000085). This is inferred, not the actual unwound pending vector.

Source at `68fc261f08b9d9b767a2617e570c181d8371edd2`, `native/src/rollout/mod.rs`: `17575–17595` connects both but initializes the owner's line only; `21625–21627,21741–21749` check `connected` plus a child reference, not instantiation; `21566–21572,21598` dispatch sorted registrations; `17614–17639` divides by the stored extents. Check eviction/unlink separately (`16376–16401,16551–16590`) rather than assuming the precise trigger was Blink. `17843–17894` already handles coincident endpoints; that is a different issue.

Binary cross-check: `sha256sum native/artifacts/rl/libbopl_sim.so` was `26d86e6a698d32fd6a5f290c3e21257ba121bac2acff5c59c3be02ddf084614a`. `objdump -dC --no-show-raw-insn` on that library: `0x3accc2` and `0x3dde3a` check node fields; `0x3e76bf` indexes a 504-byte node via `world+0x11a8`; `0x3e770b` loads extents at `+0x190`; `0x3e7cfb/0x3e7d07` branch on zero to `0x3d8caf`. This reaches the shared unwind call ending at `0x3d8cec`, also found below the crashing thread's stack pointer. **Stale PC, not a backtrace**: other branches share that call. The actual zero denominators and eligibility are the stronger evidence.

## Isolated regression, 2026-12-12

`line_ownership.patch` is a candidate **not applied to the shared simulator**. The canonical `game/sim/Gameplay/SimpleSparkNode.cs` (game revision `4447af16fde2ec5ac83fd9add7e16f46f423a0ec`, identical to the exported script) marks both nodes connected at 190–191 but creates a line only for the caller at 207–213. Activation/update require a line at 117 and 245; deactivation destroys owned lines at 155–157 and 173–175. `PlaceSparkNode.cs:22,47–57` uses a two-node ring and attaches to the other node. Accordingly, an optional pending tick now represents a real unregistered prefab. Only the owner schedules it; registration, destruction and reattachment clear it; pooled nodes start without one. Geometry and the pending-quiet cache consult that state. No epsilon, dropped steps, kit exclusion or reward changes.

`regression.rs` injects a reduced graph and exercises actual Rust connection and registration, not a reimplementation of the predicate. The tests use the normal test reset, **not the original action stream**. The second injects cancellation before registration, then checks fresh reconnection. The third simulates a freed slot and calls the real pool replacement. The two pre-existing tests cover partner disconnect on platform removal and raw vs clamped node scale.

| Test profile, `--lib tesla` | Existing tests | Core graph | Cancel/reconnect | Slot reuse |
|---|---|---|---|---|
| Original f64 | 2 passed | division by zero | cancelled line reappeared | division by zero |
| Patched f64 | 2 passed | passed | passed | passed |
| Patched q32 | 2 passed | passed | passed | passed |

Zero ignored in each invocation. Both original panics hit `src/fixed.rs:804:31` ← `register_tesla_line` at `src/rollout/mod.rs:17639:22` ← `register_pending_objects:21598:50`. The separate cancellation failure at `regression.rs:77` had **valid nonzero extents**: a zero check would silently leave this bug. This demonstrates sufficiency of the recovered graph, not the exact sequence producing it, release-build replay, live parity, or a full-suite result. Preserve the frozen H01 inputs; enable backtraces and crash-capable recording under a new protocol and measure overhead separately.

### Lifecycle review, 2026-12-12 10:39 ET

Added `lifecycle.rs` and expanded the candidate against the same source blob (`5c884e3a1ae9c993e044545fdd5c7e864664bbf5`). With both regression files, baseline f64 **3 passed, 7 failed**; patched **10/10 f64 and 10/10 q32**. The three baseline passes are the two pre-existing tests and the ordinary full-step control below. The first ownership-only patch still failed lifecycle checks.

- **Stale-link mechanism, conditional.** Three real `spawn_tesla_node` calls, with append/Init between them but omitting intervening movement and partner updates. The third evicts slot 0. With *no* black hole present, `black_holes_tick` (called unconditionally at `mod.rs:9409`) changed its flags `0x8014 → 0x80000000`: stripped both the closing callback marker and composite membership. After the normal purge/drain, node 1 still had `child=Some(0)`, even after player 2 reused slot 0 with no parent. The wall still counted **three** children instead of two. With the candidate, flags stay `0x8014` until the purge, which writes `0x80008000`; drain clears the link, reusing the slot no longer crosses owners, and the wall counts two. Merely preserving the FIX bit in `drop_destroyed` would miss the mass rebuild. A separate simulated late casualty (removal after physics, as in `HoleTarget::Node`) also left two instead of one next pass originally. The change leaves Tesla circles only to `remove_destroyed_colliders` (`mod.rs:34358–34403`, `DetPhysics.cs:1588–1599,2439–2466,2731`), not the early pool cleanup. Other pools unchanged.
- **Not established as H01's trigger.** A public `RolloutWorld::step` control uses the same map, seed, kits, warmup, stocks and limit, separate teams, P1 idle and P2 slot 1 pulsed every four ticks, *not* the missing action stream. The third cast at elapsed 234 unlinks properly even unpatched. A disposable backtrace on the ownership-only variant showed `tesla_cast_tick → move_only → move_along_surface → cast_in_run → remove_destroyed_colliders` before `black_holes_tick` (already `0x80008000` at entry). The direct-spawn regression shows what happens **if** no purge intervenes; it does not prove that ordering occurred in H01. A standard grounded cast itself runs these rays even at zero speed (`world.rs:1194–1205`, `platform_motion.rs:218–221`).
- **Line vs orb.** For a connected owner with a null child, `SimpleSparkNode.cs:245–254` destroys only its line. Tests unlink before Init, after Init and in a synthetic still-batched UpdateSim; the surviving orb stays connected, finishes EnterOrb and turns lethal. A genuine queued line initializes before a later UpdateSim notices a null child. The missing-child check does not synthesize geometry for non-owners.
- **Updater teardown.** `Updater.cs:89–109,258–284,289–303,330–344`: `DestroyFix` marks all members now; uninitialized members drop before the next sorted append. Four reduced cases cross batch/list × opening/deferred node removal. All six line members are marked at the node callback (not the initial deferred request), gone by the next walk, and a sentinel prefab aliased to the non-owner's unused base remains intact. The active line row carries `E_FIX_DESTROYED` until closing cleanup. **Limit:** Rust bulk-removes marked list members after callbacks. In C# a younger line already visited by the reverse loop can retain dead entries until the next sweep (opening → closing, closing → next opening). No claim of identical intermediate list indices or callback order. Tests do not exercise a Macho reattachment while still owning a line; that edge needs an oracle trace before changing behavior further.

Full patched `cargo test --lib` (one test thread): **106/107 f64, 96/97 q32**. On unpatched source with `--skip tesla_` (10 filtered): **96/97 f64, 86/87 q32**. All four had the same sole failure, `rollout::tests::rope_attached_rock_skips_player_bounce_impulse` at `src/rollout/circle_box.rs:1289:17`, observed `(0, 3)` vs expected `(0, 2)`. This is pre-existing; neither full suite is green.

### Reproduction in a disposable copy

From repo root at the source revision above, with game data, offline dependencies and no PAUSE. Used rustc 1.100.1, CPU 6 for lifecycle review (7 for initial graph tests), nice 19, CUDA hidden, one test/build thread, separate source and target, 140 s timeout per leg, pause/disk guards during each leg. Commands below show the test setup; retain campaign resource and PAUSE checks if rerunning.

```bash
set -eu
root=$PWD; d=$root/train/research/tesla_abort
w=$(mktemp -d "$d/.private-XXXX"); trap 'rm -rf -- "$w"' EXIT
mkdir "$w/native"; cp -R native/{src,build.rs,Cargo.lock,Cargo.toml,.cargo} "$w/native/"
cp "$d/"{regression,lifecycle}.rs "$w/native/src/rollout/"
sed -i '/^    fn test_config() -> CConfig {/i\    include!("regression.rs"); include!("lifecycle.rs");' "$w/native/src/rollout/mod.rs"
export BOPL_GAME_DATA=$root/game/native CARGO_TARGET_DIR=$w/target CUDA_VISIBLE_DEVICES=''
export CARGO_INCREMENTAL=0 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 CARGO_PROFILE_TEST_DEBUG=1 CARGO_PROFILE_TEST_CODEGEN_UNITS=1
run() { (cd "$w/native" && taskset -c 6 nice -n 19 timeout 140s cargo test --locked --offline -j1 "$@" --lib tesla -- --test-threads=1); }
if run; then echo 'Unexpected green baseline'; exit 1; else test "$?" = 101; fi
# Check the seven expected test failures above, not a compiler failure.
patch --batch --fuzz=0 -d "$w" -p1 < "$d/line_ownership.patch"
run
run --features q32
```
