# First-scene check · December 12, 2026 ET

**The opt-in changed the actual opening scene on both bot seats. None of the four sessions qualifies as live.** One private Linux build, 142B EMA with derived D0 sidecar, repeat four, scripted keyboard, fixed kits and world seed 25117179. Both visits set `BOPL_LEVEL_SET=3` without forcing a level. The control left the opt-in unset. Sampler seeds are unique for attribution, not a pairing for score comparisons.

| Visit | Bot seat | Sampler | Tick 1 scene (RL / build) | Active packets | Decisions |
|---|---:|---:|---|---:|---:|
| Control | 1 | 143101 | Level1 (0 / 6) | 4,920 | 1,230 |
| Control | 2 | 143102 | Level1 (0 / 6) | 361 | 91 |
| Opt-in | 1 | 143201 | Level4 (3 / 9) | 395 | 99 |
| Opt-in | 2 | 143202 | Level4 (3 / 9) | 400 | 100 |

All four players exited 0. All four q32 endpoints matched, with 6,080 shadow comparisons. Both visit audits exited **1** as required: `round 0: frames` alone on every leg (batch and capture clock). Each visit caught all 14 wrong plans. No alteration to production frame acceptance. Each launch logged 30 `ResolutionSelector.Update` exceptions and Steam, shader and audio warnings during startup; independent review found no error, failure or exception lines from round start onward.

An independent standard-library decoder checked source and launch hashes, plans, closures, frames, first-tick witnesses, authored spawns (within 0.0000041), scripted input and every replay packet against the traces (6,076 packets, 1,520 decisions). It did not independently execute the simulator or negative controls. This is not evidence of physical input binding, displayed frames, latency, human play, outcomes, other maps or an installed change. A focused rendered run without the capture clock remains necessary and would not itself prove physical timing.

## Reproduction record

Source `e76a3e43`, [contract](README.md), [joint plan](plan.json), [closure](legs.closed), [report](report.json). External SHA-256 pins before play:

- Joint `076f69e52a6960df44ceb7096f625ab5a1d40efd4ae77b1ab02d62d75038164e`
- Control `a7e43e5c2e074a6be602bc4c30ccf87eb6db982065f4b0bcc04c3beea0688faa`
- Treatment `3951eda88ae802e5d53172b349c5beae27eec311079d86a793ef807324aa0ceb`

Isolated CPU 5, nice 19, CUDA hidden. Prepare `run-p2255747-i6461073.service` (22.661 s); legs `run-p2258684-i6430564.service` (20:45:24–20:46:33 ET, 68.822 s); evaluate `run-p2269479-i6484467.service` (1.282 s). Closed SHA-256 `fe83000326c13dfff18084a482a4ae73894a08c37748137f31241ea4577985e4`; identical report on re-evaluation `5e2e9782a5828e8dea509f2d97a4bdc06b61b5b08847866079259918c59a61d5`. Private stripped archive `native/artifacts/rl/scene-control01/` (59 files covered by `sums`, digest `17cb9e2d508f1120567aa112ef89c0bf7dfe8c23851eafbee5a854ad5b257324`) rechecked before removing the disposable build. The archive is not a runnable copy.
