# The five Mac clock residuals were a Drill observation mismatch · 2026-12-12

**q32, delay 9, `BOPL_RL_FORM_BODY=0` reconstructs all 4,144 decisions and all 16,543 active ticks in the 14 archived December 11 development games.** The same setup at delay 0 matches 466 decisions. This is attribution of an old policy, **not** a recommendation to add delay, a test of playing strength, or shadow admission. The [original audit](../mac_runtime/README.md) used the training export (`=1`) and matched 4,016 decisions.

[Report](report.json) · [Probe](probe.py). Only the Rust form export changes between the two q32 delay-9 arms. With the same replay inputs for both seats, all 16,557 state packets (including final states) agree except the documented flags and two velocity fields of 277 Drill states. The five games with these states are exactly the five games with misses. The other nine never produced a stamp. All worlds matched natural end tick and winner for every game.

| Round | First Drill state | First changed actor row | First changed action | Export on → recorded `(aim,buttons)` |
|---|---:|---:|---:|---|
| 4 | 464 | 476 | 476 | (4,0) → (5,0) |
| 7 | 893 | 904 | 904 | (153,15) → (28,15) |
| 8 | 781 | 792 | 796 | (12,0) → (59,0) |
| 11 | 342 | 352 | 352 | (254,0) → (254,1) |
| 13 | 1,129 | 1,140 | 1,140 | (59,0) → (61,0) |

Episode ticks after the 240 neutral ticks. Each first actor difference is the first multiple of four at or after `first Drill + 9`. The first changed fields begin at self-body column 87. Rust [stamps](../../../native/src/rollout/mod.rs) Drill velocity and underground state on the published entity only. The [v4.3 writer](../../bopl_obs_v4.h) then uses the moving form instead of the frozen slime's velocity and rotation. The [Unity writer](../../../bridge/RlObservation.cs) lacks this [training-only extension](../../../sim/abi/bopl_rl.h); the v4.3 bit also controls unrelated geometry, so disabling that whole bit is not the same test.

**Sampler control.** Until and including each first miss, the probe reconstructs all three native SplitMix64 draws from the journal sampler seed (buttons, conditional aim, hold), checks the allowed masks agree and verifies every sampled head. Under fixed masks and uniform draw `u`, the target interval's nearest cumulative boundary `p` requires at least `|logit(p) − logit(u)| / 2` change in maximum absolute head logit in real arithmetic: changing every logit by ≤ε moves log prefix/suffix odds by at most 2ε. This bound ranges from 0.00030 in round 4 to 3.94 in round 7; four exceed 0.73. More directly, switching off the export alone fixes **every** miss without any numerical or RNG changes. The ordinary training (non-q32) simulator with the export off still misses seven decisions; this audit does not localize those.

**Independent check.** The installed September .NET library, given the split assets in their original directory layout, passes ordinary replay source/catalog checks. Its entire state stream equals q32 off in 12 games including all five above. In rounds 1 and 2, the sole wire differences are missing creator flags (bits 16–23; added in `74d4c0b6` after that library's build). This changes actor rows and reduces .NET agreement to 3,328/4,144. The library reads its source label from a resource at runtime: matching labels do not prove matching compiled bridge code. The Rust worlds use the offline replay reader's placeholder mode, never the shadow path. No pins, installed libraries, models or recordings changed. Matching actions does not imply every historical live observation was identical.

Reproduce from repository root with the archived local artifacts (including the exact .NET build); single CPU affinity, GPU hidden:

```sh
d=train/research/clock_residual
nice -n15 native/artifacts/rl/venv/bin/python -B "$d/probe.py" | diff -u "$d/report.json" -
```
