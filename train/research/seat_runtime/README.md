# Linux Unity bridge probe · 2026-12-12

**Both forced bot seats passed with a synthetic keyboard and a synthetic gamepad.** This is a runtime wiring test, not human play or a strength test. See [report.json](report.json) for the exact binaries and per-leg traces by hash.

- Linux Mono Unity player, map 0, world seed 25117179, sampler seed 1234, normal duel, stocks 0, no pickups or search. The bot used `renew_ab/direct_12401/checkpoints/policy-032768000.bin` and the original zero-delay sidecar. Swapping seats moved bot kit `[2,4,14]` and color 1 between P1/team 1/spawn 0 (x −14.38) and P2/team 5/spawn 1 (x +12.72). The device, `[4,14,2]` and color 0 stayed on the opposite player.
- Both players recorded 240 neutral packets despite jump + right already down on the synthetic device at level tick 215. The jump edge occurred at 241; left and released jump appeared at 261. The verifier checks every recorded movement/jump packet, device binding samples, replay checksum, roster and clocks.
- Every one of 1,930 decisions encoded episode tick `e` at `e=0,4,8,…`. Every one of 7,720 bot packets matched the replay at level input index `240+e` (zero-based) including repeats; none pressed multiple slots. Shadow remained in sync for 7,724 comparisons including terminal states. q32 replay also ended naturally at the exact recorded tick with matching winner flags. **Two distinct bot traces**, each reproduced across devices, not four independent samples.
- A fifth leg (P2/pad) changed only the private diagnostic sidecar clocks to 9. The encoder saw `0,0,0,3,7,…` instead of `0,4,8,12,16,…`, matching `max(0,e−9)` on all 1,785 decisions. This checks sensitivity, not the performance effect of delay. No training, live or default model files changed.

## Reproduce

From repo root on the configured Linux host with the local game build, .NET SDK, PufferLib sources, replay ABI, q32 build and model installed:

```sh
native/artifacts/rl/venv/bin/python -B train/research/seat_runtime/probe.py > /tmp/seat-report.json
# Recheck a trusted run directory printed on stderr; loads that run's q32 library:
native/artifacts/rl/venv/bin/python -B train/research/seat_runtime/probe.py --verify /tmp/seat-runtime-EXAMPLE
```

`--model` accepts a compatible zero-delay single-slot renewable model. The probe uses two CPUs at low priority, no rendering, and a separate HOME per launch. It leaves a private temporary directory (~563 MiB here); remove it after inspection. Compilation hashes can differ on rebuild. Never ship these instrumented copies. The probe uses a temporary player, compiles game and bridge against its managed references, drives character readiness and virtual input via `SeatProbe.cs`, fixes the world seed and logs input samples. It instruments the native encoder's source tick and shim output, **not** the seat mapper, `RlAgent` or input override path. Compare under the default [shadow](../../../docs/SHADOW.md) rules, not raw memory equality. Rust reports placeholder identity; replay `check_identity=False` does not certify source identity.

Limits: headless MainMenu emitted resolution/graphics and Steam errors before gameplay, no logged exceptions after spawning. No physical HID, mouse aim, rendered timing, Mac build, random seat sequencing, alternate maps or qualified humans were tested. Target-platform checks and the separate [human protocol](../human_audit/README.md) are still needed. Do not use headless capture-clock timing as evidence of live latency.

## Fixed-kit regression

The old no-picker bridge ignored `BOPL_AGENT_KIT`, using the checkpoint default. The patched bridge checks the loadout against the available catalog and checkpoint pool, then assigns it before spawning. `probe.py --kit 16,28,14` exercised Roll / Beam / Platform rather than the checkpoint's `[2,4,14]`. The [aggregate](roll-beam-platform.json) passed a second `--verify DIR --kit 16,28,14` check. Both devices produced the same trace for each seat: 7,254 decisions, 29,016 packets and 29,020 shadow comparisons across the four D0 legs. Kit order matched the top-level log, bot entry, player and replay in all five legs; the D9 sensitivity leg had 857 decisions. The first attempt timed out in P2/keyboard before terminal at the original 45 s wall limit; the **entire** suite was repeated with 150 s per leg. These are two more distinct D0 trajectories, not four independent replications.
