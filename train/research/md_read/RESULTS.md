# MD01 · fixed checkpoint comparison, December 12, 2026

**Keep 142B as the reference, not a promoted candidate.** The [registered direction guard](../mature_duel/README.md) passed. The equal mixture estimates 142B's score against one related checkpoint, not the effect of another 72B training decisions, and not strength against people. Both EMAs declare nine ticks in training; both played at zero added delay, repeat four. This was q32 CPU with the installed native policy, FORM_BODY off; not Unity or the FORM_BODY-on GPU panels.

| Cell | Wins / losses / draws | Both dead / timeout | Mean ticks | 142B score [95%] | Sudden death / ≥6,960 | Flag as draw | Cutoff as draw |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled | 2,115 / 1,683 / 170 | 61 / 109 | 4,836.6 | 55.44 [53.97, 56.92]% | 1,962 / 1,962 | 53.43% | 53.43% |
| Independent kits | 1,048 / 896 / 40 | 25 / 15 | 4,264.1 | 53.83 [51.72, 55.94]% | 840 / 840 | 53.86% | 53.86% |
| Same multiset, different order | 1,067 / 787 / 130 | 36 / 94 | 5,409.1 | 57.06 [54.97, 59.14]% | 1,122 / 1,122 | 53.00% | 53.00% |

A draw pays ½. Intervals use 124 map means, not 3,968 independent observations. Four deals per map per cell, each crossed over both assignments and seats. The two sensitivity rules happened to affect **exactly the same games**, not independent corroboration: the first flag was always at 6,962, and no game ended at 6,960–6,961. The pooled recoded interval was [52.35, 54.50]%. In reordered kits late results account for 4.06 percentage points of the original score; no corresponding lift in the independent cell. Neither kit law models free human picks.

## Audit trail

- Registered pin `646577c2c4ec9926ae7f9aa941bc926bf83b6ef10f89a2b376c2f0f44a803bb7`; schedule `431c8b469a398156ff53988b11646fce3f9a670162a712fc394247f36aa9d5ae`.
- `bopl-mature-duel01` finished at 16:43:30 ET, 7:35:12 wall / 7:26:11 CPU including the excluded duplicate preflight. 19,191,475 scored episode ticks. Journal: 176 observation-overflow warnings (82 at 49 entities, 54 at 50, 40 at 51). The [writer](../../bopl_puffer.h#L524) logs the first overflow, not the peak; retain all games. These are log lines, not counts of distinct games or proof of symmetric impact. Wire checks do not exclude policy input truncation.
- `native/artifacts/rl/mature_duel01/receipt.json` SHA-256 `aafa6060b53001c24e26228117304271e51148dc44b0a1566320cf2f770f2364`, games `fb28388ff6f03052cea4d9584ba289dae5860f3964ab374e611b6f55dcc6004f`. CPU `duel.py verify` passed. This checks the schedule, hashes, result consistency and scoring; it does not replay the trajectories or authenticate the receipt.
- Independent reconstruction without repository imports reproduced all 3,968 assignments and all 27 score and interval values exactly. No trajectory replay. Future receipts should bind the service invocation and per-game overflow counts so affected games can be identified.
