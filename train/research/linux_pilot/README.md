# Linux pilot preflight · December 12, 2026

**Blocked before launch.** The [installed inventory](installed.json) is for `Builds/Linux` in this checkout, not the private builds used for the [seat](../seat_runtime/README.md) and [frame](../frame_ledger/README.md) probes. The *same* archived 32.768M-step calibration weights and sidecar passed the production SHA, kit-pool and explicit integer D0 checks for both requested seats. Repeat and warmup are absent in that sidecar; verify 4/240 at runtime. The 142B Mac checkpoint is a separate negative control: both delays are 9 and the fixed-launch check rejects it.

- The installed assembly contains the level-set string but lacks the map-to-policy call, forced seats, fixed-kit validator, clock reader, frame stream and shadow markers. The installed shim lacks map and shadow exports plus single-slot and renewable-hold markers. No q32 plugin. The calibration checks for shadow **only for the parity smoke test**, not as a requirement for ordinary inference.
- The Linux launcher lacks the Mac launcher's map/frames flags and freeze/verify path. It can fall back after a failed build and hashes the staged shim. Use a private rebuilt copy, fail closed, and freeze the installed files, not the staging area. Do not replace the user's installation for this test.
- The only readable udev joystick candidate was a Keychron receiver. That is **not** proof of a physical controller, operator, or Unity binding. No input events were opened. Verify physical movement, aim and button edges on the human seat, actual spawns/teams/kit, native clock, replay and shadow on both forced seats. Require focused, nonbatch, non-capture frame records; separately measure input to displayed response. See [human audit](../human_audit/README.md). No live games or human evidence here.

```sh
# Repo root; inventory exits 1 on static blockers. Never starts or loads the player or plugins.
d=train/research/linux_pilot
python3 -B "$d/preflight.py"   # optional --build DIR --model FILE.bin
python3 -B "$d/preflight.py" --model native/artifacts/rl/v5_h512_142b/v5-142b-ema.bin
python3 -B -m unittest discover -s "$d" -v
```

`nm` reads ELF exports. Assembly and launcher marker presence is necessary for these particular implementations, not sufficient to establish behavior. The production archiver writes only disposable test manifests in a temporary directory. Even a zero exit is **not live admission**. The two tests join prior **separate** synthetic kit and timing probes by hashes and exercise stale files, missing controllers and malformed clocks against disposable fixtures.
