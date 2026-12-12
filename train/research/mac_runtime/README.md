# Mac policy clock and shadow admission · 2026-12-12

**Treat the 14 completed December 11 rounds as development games at inferred delay 9, not a zero-delay benchmark.** The first decision on which clocks predicted different `(angle, buttons)` matched nine, not zero, in **14/14** rounds (episode tick 4–20), with no earlier mismatch. Same result on both Rust builds. Replay packet `delay` was always zero; it is not the neural policy's observation age.

[Clock report](report.json) · 142B EMA, session `20261211-204153`, 4,144 decision starts over 16,543 active ticks:

| World | Exact @9 | Exact @0 | Both | Only @9 | Only @0 | Neither | Natural end + winner |
|---|---:|---:|---:|---:|---:|---:|---:|
| q32 | 4,016 | 465 | 462 | 3,554 | 3 | 125 | 14/14 |
| Training | 4,009 | 465 | 462 | 3,547 | 3 | 132 | 14/14 |

`clock.py` checks replay and model hashes, metadata, teams, kits, neutral 240-tick warmup and four-tick repeats. The Linux shim receives the map, journal sampler seed, and pre-tick Rust state reconstructed from the replay's world seed and **both recorded inputs only**. Same weights, original sidecar versus private copy with both clock fields zero. Each policy keeps its own recurrent and action history, so prioritize the first split over later correlated samples. On q32, nine matched every decision in 9/14 rounds; the other five first diverged at ticks 352–1,140. Endpoint agreement does not establish identical observations. No historical sidecar hash, loaded shim hash, assembly hash or native clock log exists in this journal. This is attribution, not counterfactual play or evidence of strength.

## Deployment blockers

- [Read-only Mac inventory](installed.json): model and sidecar match the local originals. Both clock fields are 9. The installed shim has an observation-delay marker but no learner-delay or renewable-hold marker; the assembly lacks the policy clock reader and launcher lacks `--seat`. Static markers are clues, not behavioral proof. Missing sidecar values are null, not zeros. The staged library matches the journal; the installed plugin differs after the launcher's copy/sign step. A different hash alone does not prove different code.
- [Default shadow gate](shadow_gate.json): the unmodified Linux shim with q32 **refused 14/14** current Mac replay setups, admitting a genuine September control. This tests admission, not sync. Mac bundled resources contain source `830b5767…`; both shims expect `d0562ac8…` for Rust's placeholder. The Linux Mono build's resources still contain the old pin, so its [runtime pass](../seat_runtime/README.md) does not cover this. The Mac also lacked an installed q32 plugin. Shadow/search are affected; ordinary policy inference does not require shadow.
- Game commit `4447af1` re-pinned after the split: 5,181 shared file hashes unchanged, 18 entries omitted including `StockRespawn.cs` and its metadata. The current manifest verified against `b3816cc9`. Verify the new source against q32 before updating accepted pins; do not disable identity checks. The offline reconstruction explicitly allows Rust placeholder identities and is not this verification.

Before collecting [human evidence](../human_audit/README.md), rebuild the Mac bridge, launcher, shim and q32; reject failed builds/copies/signing instead of falling back to a staged library. Freeze the actual installed hashes plus an explicitly zero-clock model/sidecar. On a consenting local development pilot with search off, smoke-test each forced bot seat on keyboard and gamepad, inspect spawn/team/device and input traces, require native delay 0/repeat 4 and `shadow=ended` with `ticks+1` comparisons, and measure rendered timing separately. No Mac launch, deployment or new games here.

## Reproduce from repository root (local artifacts required)

```sh
d=train/research/mac_runtime
py=native/artifacts/rl/venv/bin/python
nice -n15 "$py" -B "$d/clock.py" | diff -u "$d/report.json" -
nice -n15 "$py" -B "$d/shadow_gate.py" | diff -u "$d/shadow_gate.json" -
nice -n15 python3 -B native/tools/pin_reference.py --verify --commit b3816cc9f444af44b5ac36bff9279de7271b8c31
ssh -oBatchMode=yes mac 'cd ~/Documents/Coding/bopl-re/ripped/ExportedProject && nice -n15 python3 -B - native/artifacts/rl/v5_mac/v5-142b-ema.bin' < "$d/preflight.py"
```
