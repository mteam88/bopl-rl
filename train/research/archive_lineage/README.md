# Reconstructing the old human-replay sources · 2026-12-12

**The proposed Mac prefix reproduces the published count, not the training inventory.** The [conversion notes](../../../docs/HUMAN_BC.md#1-dataset) count faithful *seats*, not people or independent tests. No human is cleared as a holdout. Do not certify zero exposure for 142B or its descendants. [Ancestry](../elastic_lineage/README.md) and [individual eligibility](../qualification/README.md) are separate problems.

## What survives

[Inventory](inventory.json): the Mac journal has 818 unique replay hashes in 26 sessions. The local `human_reps/mac_human` journal is its exact 788-row byte prefix. A disjoint local development directory accounts for 14 more replay hashes with matching seat roles and failure status (not an assertion that its journal is identical). The other 16 are absent in a recursive scan of those two local trees, including alternate names and film copies: 2,416 `.rep` files, 1,592 distinct contents. This is a bounded comparison, not a whole-disk search. `duel_inputs` counts nonfailed two-player rows with at least one non-agent, non-keyboard seat; `duel_bot_2414` counts such rows with an agent assigned multiset 2/4/14. These are journal labels. No per-record fingerprints, names, outcomes or identity data in these reports.

The first **559** rows are a plausible source for the old Mac conversion: 17 sessions, one agent each, no failed games or keyboard seats, 393 duels (368 with that agent multiset), 164 three-player and two four-player games. The last timestamp is October 15 at 02:44:56 UTC, the next is 20:13:23 UTC, bracketing both the author and commit times of `a746248f`. The [converter](../../../eval/human_dataset.py#L92) deduplicates Mac first. It does **not** apply the later [audit exclusions](../human_audit/README.md).

## Same recorded packets, different simulator

[Endpoint reconstruction](endpoints.json): 393 duels across 11 session labels, 509,524 recorded ticks including neutral warmup. Replay **both** ordered input streams with zero packet delay, no inference and no added delay. Check bytes and header against journal; all duel kits agree. In 17 three-player games kits disagree, so don't extend the statement to multiplayer. FORM_BODY and periodic spawns off. Placeholder Rust identity checks bypassed offline only. No mutation of the original recordings.

| Installed library | Old acceptance rule | Exact natural terminal | Exact among 41 later exclusions |
|---|---:|---:|---:|
| Converter path (q32) | 380 | 380 | 39 |
| Training/audit path | 362 | 360 | 38 |

The old test compares winner flags and allows an end up to four ticks early with the episode capped at recorded length. The strict test moves the cap one tick beyond the recording and requires a natural end exactly on the last input with both flags matching. Strict: 360 both, 20 q32 only, 13 neither. The **380** agrees with the documented Mac component of 689 faithful seats; the [371-game audit](../archive_q32/README.md) instead starts at 788 and removes all non-duels and 41 rows. Its 360 q32 matches are a different set and denominator.

An independent decoder calling the Rust ABI directly confirmed both classifications with FORM_BODY off and on. It also found a player coordinate disagreement in every duel by tick 172, typically one raw Q32 unit at first disagreement. Endpoint agreement is not state equality, and state differences alone need not change actions. These are the installed libraries, not authenticated historical builds. No original conversion manifest, cache membership, training split, or human identity follows from aggregate agreement.

## Numbered archive: a hypothesis, not an index

[Numbered comparison](numbered.json): neither the original old `index.jsonl` nor a complete dated mirror is available here. Test **330–1303 inclusive** because 329 predates BOPLREP2, 1303 precedes the Oct 10→12 mtime break, and the interval spans the documented 974 files. The boundaries are inferred, not held out. Of 908 numbered replays (330–544 and 611–1303), 483 match the prefix by bytes and source number (384 duels, 97 three-player, two four-player). The remaining 425 include 169 duels (47 with a keyboard seat, eight without an active tick), 255 three-player and one four-player. The deduplicated three-player count 164+255=419 agrees with the notes. Nine additional Mac replays carry source numbers in the 66-number gap; **57 numbers remain unresolved even under this hypothesis**. Do not assign roles or training membership by filename, mtime or subtraction. The original old index supplied seat and opponent information absent from this reconstruction.

## Reproduce privately

From repo root with the original local artifacts, no inherited `BOPL*`, one idle CPU, CUDA hidden, `-B`, nice 19 and numerical threads one. `fingerprint` reads the source journal and its top-level files and streams private replay and role hashes to `compare`; never publish that intermediate. Run on trusted snapshots only. Neither hashes nor the two readers authenticate the historical provenance of a journal. New rows change the inventory.

```bash
set -eo pipefail
d=train/research/archive_lineage
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
p() { nice -n19 taskset -c 8 native/artifacts/rl/venv/bin/python -B "$@"; }
p "$d/test_archive.py" -v
ssh -o BatchMode=yes mac 'cd ~/Documents/Coding/bopl-re/ripped/ExportedProject/native/artifacts && nice -n19 python3 -B - fingerprint' < "$d/check.py" | p "$d/check.py" compare | python3 -m json.tool | diff -u "$d/inventory.json" -
p "$d/endpoints.py" | diff -u "$d/endpoints.json" -
p "$d/numbered.py" | diff -u "$d/numbered.json" -
```
