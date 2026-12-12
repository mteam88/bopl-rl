# Older Mac duels: which simulator reproduces the recorded ending?

**Use q32 as a separate fidelity check.** On identical packets, fixed-point q32 matched the recorded natural end tick and both winner flags in **360/371** games; training arithmetic matched **337/371**. All 23 discordant games favored q32, spanning 9 of the 12 session labels. This is an offline development diagnostic, not 371 independent trials, a human benchmark, a deployment gate or an estimate of how often the bot wins.

| Source label / stocks | Games | Both exact | Only q32 | Only training | Neither |
|---|---:|---:|---:|---:|---:|
| Old / 0 | 325 | 302 | 16 | 0 | 7 |
| Old / 2 | 34 | 25 | 5 | 0 | 4 |
| New / 0 | 12 | 10 | 2 | 0 | 0 |

- **Real trajectory drift, not just terminal accounting.** Fresh f64 and q32 builds from the same sources, data and compiler reproduced every respective pinned endpoint tuple (status, tick, winner flags). In all 23 recovered games, the simulators already disagreed on a player's death count *before either terminated*; 18 also differed by at least one world unit on a player x or y coordinate. Three games with matching endpoints also crossed that distance threshold. Training `FORM_BODY=1` changed zero endpoints versus off, with actual stamps observed in 49 games. This tests recorded actions, not how a policy reacts to different observations.
- **Residuals:** 9 early (none one tick early), 2 still open at the final recorded input, in 3 session labels. P1 jump was down on the first active packet in 9/11 misses: 9 misses among 22 jump starts vs 2 among 349 others. In a **post hoc sensitivity test** clearing only that first continuous jump hold in a private copy of *all 22* jump starts restored all 9 misses but broke 10/13 exact games. Consistent with the [historical stale jump edge](../../../docs/INGAME_SEARCH.md), not proof: suppressing a hold is not editing a device's edge memory. Do not apply this rule or count altered inputs as validation. Keep 360/371. Test both conditions around live resets and record device edges.

## Scope and reproduction

[Report](report.json) uses the [human audit](../human_audit/audit.py) exclusions: 788 rows less 376 non-duels and 41 excluded; 371 distinct replay SHAs, 120 maps, P2 bot throughout. Only 233 unique `(session, round)` keys; **join by replay SHA**. Validate BOPLREP2 checksum, journal hash and metadata, known source/catalog labels, neutral 240-tick warmup and zero packet-delay fields. Use the replay world seed, not the journal sampler seed. Replay both angle/button streams each tick, including non-ability bits, no inference or added delay. 385,934 active input pairs available. Stop each world independently at a natural terminal or last recorded input. No extrapolation. Cap 2,160,000; truncation or ABI failure aborts. Periodic spawns off (historical setting not attested). Rust placeholder hashes explicitly checked offline; no shadow gate change. No archived live wire bytes, no claim of Unity equivalence. See [identity limits](../mac_identity/README.md).

From repo root with original local archive, pinned libraries, clean `BOPL_*` environment, private `game/` data and cached Rust dependencies. The build stages only locked crates under this directory. It refuses an existing `.paired/`; skip build only if still using the same verified pair. Build took 90 CPU seconds; one audit took ~14. The audit, including diagnostic, reproduced byte for byte twice. Fresh compiler hashes may vary; investigate any difference.

```bash
set -euo pipefail
d=train/research/archive_q32
bash "$d/run.sh" test_audit.py
bash "$d/run.sh" build.py
bash "$d/run.sh" | diff -u "$d/report.json" -
```
