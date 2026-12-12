# Factual recovery of the archived scripted opponent

**The current Linux shim reproduced every recorded P2 angle and button word in all 65 games.** All 65 natural end ticks and both winner flags matched on the pinned fixed-point Rust simulator. This makes these scripts plausible *common opponents* for one narrow historical comparison. It does not estimate any replacement's performance or measure head-to-head strength against people.

| Historical shim SHA prefix / hard script | Exact resets and endings / games | Wrong decisions / compared | Wrong active packets / compared |
|---|---:|---:|---:|
| a7a0d82f / mixed-v2 | 26/26 | 0/4,575 | 0/18,259 |
| a7a0d82f / evasive-v2 | 15/15 | 0/4,774 | 0/19,075 |
| **a7a0d82f** | **41/41** | **0/9,349** | **0/37,334** |
| dd8cfb95 / pursuer | 9/9 | 0/973 | 0/3,879 |
| dd8cfb95 / archer | 7/7 | 0/860 | 0/3,434 |
| dd8cfb95 / mixed | 4/4 | 0/713 | 0/2,846 |
| dd8cfb95 / evasive | 4/4 | 0/491 | 0/1,957 |
| **dd8cfb95** | **24/24** | **0/3,037** | **0/12,116** |
| **All** | **65/65** | **0/12,386** | **0/49,450** |

No missing decisions or active packets. The denominators count each replay once, including the final partial four-tick block. These are deterministic reconstruction checks, **not** independent win trials.

## Fixed population and procedure

- Use the [archive audit](../archive_q32/README.md) selection: 788 journal entries minus 376 non-duels and 41 exclusions, no further failed or duplicate replay SHAs. Of 371 eligible games, 305 were not scripted and one script used two stocks. Keep **every** zero-stock script, without filtering on outcome or reconstruction. Three session labels, 51 maps, 65 world seeds, 53 script seeds. Human P1 always Bow/Platform/Dash `[4,14,2]`, script P2 Dash/Bow/Platform `[2,4,14]`. Neither seat uses keyboard controls. This cannot support a generalist or contemporary human benchmark.
- Validate BOPLREP2 checksum, full replay SHA, source and catalog labels, session journal metadata, seat assignments, kit order, clocks and neutral prefix. Set colors from the replay. Reset q32 with the **replay** seed, in contrast to the **journal** seed for the resolved script. Verify the initial player and slime rows. Replay the first 240 neutral packets separately from level tick zero: every exported state byte at the start of play matches automatic warmup after normalizing only `episode_ticks` and `warmup_ticks`. This checks agreement between two simulator reset paths, not Unity device edge memory.
- Run the script as the in-game agent, with no simulator handle for script rollouts. Call once per active **pre-tick** state, before feeding that tick's inputs. Compare only observable aim and all button bits, not unobserved internal hold decisions. Verify four-tick repeat independently on each stream. Step the world on **both recorded inputs only**, even if a prediction differs. No extrapolation past terminal or last packet. Require natural terminal at the recorded tick, neither failure nor truncation, and exact winner flags. The cap of 2,160,000 ticks is deliberately nonbinding. Reset both handles and require the complete state and prediction trace to repeat exactly.
- **Effective D0**: `observation_delay` reports nine for the shim's neural observation buffer. Scripts instead receive the current state in [agent dispatch](../../bopl_agent.c#L664), [phase setup](../../bopl_agent.c#L614) and [script dispatch](../../bopl_puffer.h#L1982). No artificial delay was added. Zero packet transport delay is checked separately, not used to infer observation age. Historical code references under `native/rl/puffer/` are `808fb70adcf4f9545b54aeaa14c832e95d701fa5` (`bopl_agent.c` 309/348, `bopl_puffer.h` 550) and `cd643c713c4b2ed9fab353787c4b5a808a5a0667` (413/456 and 699; roster passes through the same seed at 308). They establish the historical design, **not** build provenance of the two journal shim hashes. Hard difficulty disables the usual reaction skips and aim noise; agreement cannot identify RNG seed by itself.
- Matching all P2 packets implies that substituting the reconstructed P2 on **these same human inputs in this simulator** would give the identical path by induction. It does not prove the old Mac executable agrees off that path. The archive lacks live wire states and Rust reports placeholder source/catalog hashes. Periodic spawns and form-body export were off here; historical settings are not attested. No live identity checks changed. A future comparison must re-run the script responsively, not play an archived tape after P1 changes. No replacement was tested or selected.

## Reproduce

Run from repo root with the local archive, venv and exact binaries in [report.json](report.json), no ambient `BOPL_*` overrides. The runner uses CPU 5, nice 19, one thread, CUDA hidden, a 180 CPU-second ceiling, >20 GiB free and pause guards. No build, network, client, log or replay writes. Tests use synthetic packets to verify mismatch handling, recorded-input advancement, missing tails and wrong or open endings.

```bash
set -euo pipefail
d=train/research/script_reference
"$d/run.sh" --test
"$d/run.sh" | diff -u "$d/report.json" -
```

Two full checks produced byte-identical reports. Report SHA-256: `9a075c402702ba5db721ac065e7f501e6fcafe5cd0f3212322e46265ebde5b33`. `replay_id_digest` hashes the concatenated binary replay SHA-256 values in selection order; `trace_ledger_digest` commits to per-game identity, counts, first mismatch and trace hash. The report includes the input and code hashes, not raw replay data. Any incomplete or mismatching reconstruction returns nonzero; do not silently shrink the denominator.
