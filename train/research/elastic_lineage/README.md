# What is the 142B parent? · 2026-12-12

**Local B is byte-for-byte the final EMA from `scale_v5_h512_200usd_r2b/anneal` in the volume snapshot.** The launch trail points to 70B as an ancestor. Count 70B as a relative, not an independent transfer target. This corrects any inference of shared actual seed or initialization from the inherited sidecar in [the original proposal](../proposals/BROAD_REPLICATION.md); it changes no frozen trial, guard or score. Don't count the earlier `r2/anneal` as a training phase.

## Snapshot checks

`python3 -B train/research/elastic_lineage/check.py /path/to/private/volume-mirror` from the research checkout, offline. Requires the 21 files under the relative paths in [files.json](files.json) and the original local copies under `native/artifacts/rl`. No download, launch, tensor loading or model inference. Checked on the read-only retrieval from `bopl-rl`; missing and byte-modified final metadata each refused. Keep originals, command logs and summaries private. These hashes identify the retrieved bytes, **not** what a particular worker loaded historically.

| Snapshot key | Weight kind | Phase learner decisions | Rounds / done ranks | Weight SHA-256 prefix |
|---|---|---:|---:|---|
| s4 | EMA | 3,000,041,472 (sidecar) | — | `4a9a2030` |
| cal | EMA | 11,997,806,592 | 1,907 / 4 | `1b618b00` |
| 70b | EMA | 4,001,366,016 | 636 / 4 | `11b48c0d` |
| restart | live | 16,005,464,064 (sidecar) | no coordinator in evidence | `60c481aa` |
| body | EMA | 39,988,494,336 | 1,589 / 8 | `09c8e9f8` |
| zero | EMA | 0 | 0 / 0 | `09c8e9f8` |
| 142b | EMA | 16,005,464,064 | 636 / 8 | `b6b0a6a1` |

Local S4, 70B and 142B binaries and corresponding metadata all match. Local `investigate_142b` body/anneal/anneal2 summaries match the volume coordinators for body/zero/142b, respectively, and the final evaluation matches anneal2. The short `133edf6aa5650ffc` checkpoint digest in the last coordinator is for **live**, not EMA (`b24ead12:train/elastic_sync.py:323`). The calibration coordinator has *two* final evaluations at the same step and path; the stored evaluation matches the first, not the last. Both name the same extra rivals. No calibration score or duplicate training increment inferred. `restart.eval` references the **EMA sibling** of `restart`, not the live file.

Every checked downstream sidecar is exactly the S4 template with the hashes, byte count, phase counters and live/EMA kind set as in `b24ead12:train/elastic_sync.py:166–176`. Even `config.init_weights`, seed 115 and top-level `step` are inherited. The exposed phase counters are not lifetime counts. Do not read optimizer state, actual training seed, ranks, precision, reward, delay, or ancestry out of those repeated fields.

## Requested chain, not execution proof

- **S4 → cal:** inferred from the `vs_v5_54b_s4_ema` extra and the evaluator's init-stem convention (`03da143c:cloud/modal_bopl.py:2482,2520`). Not a unique path or binary witness. **cal → 70B:** local `modal_elastic_elastic_cal_16b_tf32_anneal.json` names the calibration EMA as `init_ckpt` and embeds the matching 70B coordinator.
- **70B → restart:** archived command text at 2026-12-11 11:51:18 UTC names the 70B EMA for `scale_v5_h512_200usd` with requested 112B body / 20B anneal. Not proof those budgets ran. The intermediate round-636 evaluation has `vs_policy-final-ema`, not a unique identifier.
- **restart → body:** project command record at 11:52:23 UTC requested `r2` (40B / 16B) from the **non-EMA** round-636 checkpoint; `body`'s evaluator names that exact stem. **body → zero and separately body → 142B:** anneal-only commands at 20:42:32 UTC and 2026-12-12 00:35:05 UTC both requested 16B from the `r2` body EMA. Only `r2b` has positive final anneal counters. The three local `scale_v5_h512_200usd_r2*.log` launch logs corroborate the modes. The offline checker does not parse private session history.
- Historical code copied the init metadata but could prefer an existing coordinator state over the requested init bytes (`b24ead12:cloud/modal_bopl.py:2598,2654`, `train/elastic_sync.py:254`). No authenticated remote source revision, negative resume evidence, loaded-weight readback, per-rank config or complete opponent ancestry. Treat the arrows as a reconstruction, not a certificate.

## Human exposure is unresolved

The historical v5 common arguments (`b24ead12:cloud/modal_bopl.py:325–364`) specify a 30% authored kit mixture informed by human play, league opponents and offensive style; the historical learner-delay default is nine (`train/train.py:685`). This is **not** direct human trajectory cloning, and it does not prove that no ancestor or training opponent saw human trajectories. D0 in the new experiments is explicit on both seats.

[Human BC](../../../docs/HUMAN_BC.md) describes a separate conversion/training study; neither the historical 371-duel audit nor counts of `.rep` entries establish membership. Independent metadata-only review found neither original source index installed (`rl/human-mac/games.jsonl`, `human-replays/index.jsonl` under `native/artifacts`). Recover original hash-indexed records and ordered seats or independently establish a different complete scope before [eligibility](../qualification/README.md). Do not certify an empty training inventory or use a filename join: historical conversion and caching use stems, and converted metadata alone doesn't retain the source digest (`eval/replay_dump.py:53`, `eval/human_dataset.py:346,488`). No person cleared by this reconstruction.
