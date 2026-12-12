# BR01 Step 0 · The gain survives a change of opponents

**Screen passed; review replication, not promotion.** The [prespecified gate](../broad_screen/README.md) needed a strictly positive pooled G−B. Across 17,856 simulator games, the two [DC01](../dc_read/RESULTS.md) continuations averaged **67.32%**, versus **63.50%** for their 142B parent, a gain of **3.82 percentage points**. Wins count one, draws half. Both continued policies, both rivals, both kit distributions and both seats gave positive marginal differences. This is a resource screen, not a new training replication or a test against people.

| Pilot | Games | Wins / losses / draws | Score | Reached tick 6,960 | Timeouts |
|---|---:|---:|---:|---:|---:|
| B | 5,952 | 3,689 / 2,082 / 181 | 63.50% | 2,603 | 25 |
| G 12881 | 5,952 | 3,919 / 1,815 / 218 | 67.67% | 2,389 | 31 |
| G 13137 | 5,952 | 3,882 / 1,862 / 208 | 66.97% | 2,309 | 35 |

- G−B: +4.18 / +3.47 pp by seed; +3.76 / +3.89 against K2 / R2; +3.24 / +4.40 random / authored; +3.64 / +4.01 by seat. B scored 61.17% and 65.83% against the two rivals, far from saturation. [Full summary](summary.json).
- Late games fell 4.27 pp; timeouts rose 0.13 pp. Recoding every game reaching tick 6,960 as a draw leaves +3.39 pp. [Exploratory accounting](report.json): net points above a draw, divided by **all** games, contributed +1.79 through tick 600, +1.60 at 601–6,959 and +0.43 later. These are contributions, not conditional win rates or causal treatment effects.
- On 1,284/1,488 worlds where neither role repeats a kit multiset in the same role from either G table, G−B was +3.85 pp; on the other 204, +3.68. Post hoc, no exclusions or claim of never-seen kits. Earlier training exposure is unknown.
- One shared draw per map per block (12 × 124), played in both seat orders with kits following roles for each pilot and rival. B games counted once. Zero artificial delay both seats, repeat four, FP32, TF32 off, FORM_BODY on. Six unscored strict GPU layout checks before scoring. Settings follow the pinned path, not packet-level measurements. K2/R2 are different h256 weights with non-autoregressive aim, but listed in an earlier league pool. These are not unseen experts. The two G seeds were selected together on a different panel. No p-value, training reliability, attribution to D0, or human claim.

## Closure

December 12, 2026, 15:54:56–16:10:04 ET, `bopl-br01-screen` invocation `3afe3061f5434c848a832fd07f85dfaf`. One reservation, 72 batches of 248, three boundary waits under the original GPU veto, 907.692 s wall (19.67 scored games/s including overhead). CPU verification succeeded. Plan pin `0fbc59b733772092a05581f0e4cdd20dec7a5ae501ca1c5eb758ecb85b5e5f7c`, summary SHA-256 `2353b26b6856e052fc69ceca2687e7738827ba932faa1ac6f286f47b08c4b0f1`, receipt `bd17d2402bafab92e614087db38ff71941a0da67d4163042284a95aac7f994cb`. [Reproduce](../broad_screen/README.md) then run [read.py](read.py) with the same CUDA-hidden interpreter and environment to regenerate the exploratory report. No partial reads or selection by endpoint.

## Independent reconstruction

A second implementation, importing no study code, regenerated the task schedule and allocation hash and reproduced the canonical summary byte for byte from all 72 raw batches. It matched all 17,856 rows, receipt hashes and participant identities. The exact difference was 455/11,904. All 12 paired block differences were positive. The exploratory opening split also checks out: through tick 600, B won 732 and lost 310; G 12881 won 901 and lost 298; G 13137 won 969 and lost 302 (5,952 starts each). That's more early wins, not a corresponding rise in early losses. These blocks share endpoints and are **not** 12 independent training replications.

Every raw decision count matched ceil(ticks / 4), and each seat's free plus latched counts equalled that count. This is internal consistency, not simulator replay, independent GPU parity, or a measurement of delivered observation age. D0 and the writer routing still rest on the pinned launch and task construction.
