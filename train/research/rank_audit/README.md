# R01 independent readback · 2026-12-12 ET

**Earns independent replication only.** From the two terminal flags per game and the environment timeout bit, diverse search (D) gained **10.18 score points** over native search (N), 122 better / 301 equal / 73 worse over 496 matched seat-games. The [protocol](../rank_next/PROTOCOL.md) primary map-cluster 95% interval is +5.04 to +15.32 pp (10,000 percentile draws, seed 81383999, numeric map IDs; shuffled fixture order gives +4.94 to +15.32). The interval includes +7, **not** proof of ≥7. Rescore all games reaching tick 6,960 as draws: +5.24. Descriptive D−raw +9.17 (+6.15 with cutoff), N−raw −1.01 (+0.91). D−N is positive in both tracks (generalist +7.46, stress +12.90) and seats (+9.27/+11.09). No inference over training seeds, unseen opponents, live or human games.

|Arm|W/D/L|Timeout|Reached 6,960|Mean ticks|Overrides/searches|Activations/1k decisions|Live/fork writer overflows (games)|
|---|---|---:|---:|---:|---:|---:|---:|
|R|235/23/238|12|186|4,041|0/0|10.05|14,702 (7) / 0 (0)|
|N|229/25/242|12|189|4,185|69,652/92,964|10.42|14,382 (7) / 100,914 (6)|
|D|283/18/195|7|190|4,178|36,009/65,017|15.06|13,138 (8) / 81,568 (7)|

The same 428/496 seat-games became eligible in each arm. D searched and overrode **less**, not more. Its activation rate is higher, not proof this caused the gain; after the first different action the policies occupy different states. No exclusions. Post hoc bound: even assigning every D run with a logged live or fork overflow a loss and every affected N run a win leaves D−N +8.37 pp **as a point estimate**, not a CI or an estimate of changing the writer.

From the repo root with the original private data and frozen inputs in place:

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n15 native/artifacts/rl/venv/bin/python -B train/research/rank_audit/audit.py
```

No scorer or runner imports. Verified binding, freeze, all 70 recorded inputs, ledger and key hashes; regenerated all 248 map/kit fixtures; checked order, pairing, D0, terminal timing, every saved score and work counters. Identical histories iff no override vs R. Source inspection confirms both roles D0, no real rival action supplied to search, common shadow randomness, and independent real role draws. `done.json` counts 4,163.83 CPU s excluding the 1.94 s smoke; both under one 10,800 s CPU limit. Per-step prefix evidence was checked in memory only: the ledger retains attestations and whole-history hashes, not complete traces. No independent proof of prior seed non-use, blinding, or runtime library provenance beyond those receipts.

A useful follow-up after replication is a no-ranking control sampling from the same diverse menu, to separate access to alternatives from value in selecting them. With the exact world, both observation rows and a privileged critic available to the current ranker, neither its deployment feasibility nor the value of distilling it is established.
