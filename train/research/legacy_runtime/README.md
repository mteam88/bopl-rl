# Legacy 142B EMA at D0 through the bridge · 2026-12-12

**Passed, Linux headless only.** [Run receipt](report.json) SHA-256 `7b6267ec3e21cf205e35c58712480624949525115e7c1599d45a2196c54752e5`.
The initial CPU 5 veto (56% busy, 19:47Z) was before any build or reservation. After DC01 ended the fresh guard
measured 5.9% busy. One attempt at 15:14:12–15:15:02 ET; both legs passed. A second `--verify` from the
private directory reproduced all fields except `host` and `wall_seconds`, null by design. Temporary raw captures
are local, not part of the repository. The report alone does not let another host replay them.

| Bot seat | Decisions | Wire packets matched | Multi-slot packets | Shadow checks in sync | Replay endpoint |
|---|---:|---:|---:|---:|---|
| 1 | 259 | 1,035 | 415 | 1,036 | matched |
| 2 | 250 | 998 | 306 | 999 | matched |

All 509 fresh holds picked index 0 (one decision), so these games did not exercise a multi-decision latch.
The shim's default kit `2,4,14` in provenance was overridden by the launch request: both the bridge record and
replay roster independently show `16,28,14` in order. The source and installed files were not replaced.

The [D0 dummy probe](../seat_runtime/README.md) proved the bridge with the 32.768M calibration checkpoint. This
smoke repeats it for the real incumbent's weights. Wiring only: **no gameplay or strength claim**.

## Provenance

- Weights `v5_h512_142b/v5-142b-ema.bin` = `b6b0a6a1…2c2e1e`, original sidecar = `e91f1a11…c5009f`; both untouched.
- The private sidecar is the original with **two bytes** changed: `config.learner_delay_ticks` and
  `config.observation_delay_ticks`, 9 → 0. SHA-256 `da8dcae0eba1c007577154a45439baa9eed674941e7ff6795c4823f935574132`.
  It is derived by byte replacement after pinning the original's hash, never reserialised, and lives only in the
  run's private directory with a `provenance.json`.
- Production's unmodified `freeze_launch` accepts weights + private sidecar for bot seat 1 and 2 with kit
  `16,28,14` (SHA, kit pool, explicit integer D0), and refuses the original sidecar with
  `fixed duel requires explicit learner_delay_ticks=0`.
- The instrumented shim source (the dummy's trace patch plus one extra latch log) passes a `-Wall -Wextra -Werror`
  syntax check. The private run built and loaded the instrumented version.

Two things the relabel does **not** do. The original sidecar declares nine ticks (`config.native.env` is deliberately
untouched); that is not independent proof of the historical training clock. The edit only changes the shim clock. And this sidecar carries no
`single_slot_only` / `renewable_hold`, so the legacy hold head is live: buttons latch for 1/2/4/8/16 decisions and
several slots may be down at once. The dummy's "at most one slot per packet" assertion would be wrong here.

## What the launch checked (both seats, one synthetic keyboard each, D0 only)

Same private instrumented player, world seed, map 0 and scripted keyboard as the dummy probe, whose `probe.py` is
imported unmodified for the build and the q32 replay. Per leg:

- **Production fixed launch**: `Tools/play_vs_agent_results.py --freeze-launch` before and `--verify-launch` after,
  as a subprocess; the archived row must say `seat_verified`, `kit_verified` and `fixed_policy_verified`, with every
  frozen file hash unchanged.
- **Seat, kit, clocks**: bridge record, replay header and log agree on bot seat/team/spawn side, Roll/Beam/Platform
  in slot order, `policy_clock == {observation_delay_ticks: 0, repeat: 4}`, 240 neutral warmup ticks.
- **Packets as sent**: every shim packet equals the replay wire at level index `240+e`, is constant inside its
  decision, and was encoded from episode tick `e` (not `max(0, e−9)`). The latch log (sampled heads, `fresh`,
  `hold_left`) is replayed independently against the legacy latch rule. Button masks, slots-per-packet and
  multi-slot counts are **reported, not assumed**.
- **Shadow and replay**: q32 shadow in sync for all `n+1` comparisons; the replay re-run in q32 ends at the
  recorded tick with matching winner flags.
- **Isolation**: private HOME/XDG/TMP per leg, own network namespace (loopback down), no Steam library present and
  the log must show the Steam init failure, `-batchmode -nographics -noaudio`, CUDA hidden.

## Reproduction recipe (already run; do not relaunch this attempt)

Repo root, when CPU 5 is quiet. It refuses unless pinned to CPU 5 at nice 19 with CUDA hidden, no `PAUSE`, CPU 5
under 15% busy, >28 GiB free in `/tmp` and >5 GiB RAM available. One attempt, about 11.7 minutes hard cap, no retry.

```sh
d=train/research/legacy_runtime; py=native/artifacts/rl/venv/bin/python
"$py" -B -m unittest discover -s "$d" -v          # 12 synthetic tests, starts nothing
CUDA_VISIBLE_DEVICES= "$py" -B "$d/smoke.py" --static   # provenance + production fixed-launch check
CUDA_VISIBLE_DEVICES= taskset -c 5 nice -n 19 "$py" -B "$d/smoke.py" > /tmp/legacy-report.json
"$py" -B "$d/smoke.py" --verify /tmp/legacy-runtime-XXXX   # recheck a trusted run; loads its q32 library
```

The run directory (~0.6 GiB, printed on stderr) holds per-leg `Player.log`, `trace`, `latch`, `results.raw.jsonl`,
the production manifest and archive, and the replay. Never ship its instrumented binaries.

Limits: one scripted input sequence on a single world, not an exhibition. Headless capture-clock timing is not live latency. No physical input,
rendering, Mac build, other maps or humans.
