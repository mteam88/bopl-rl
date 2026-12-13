# BR01 replication · 2026-12-12 ET

**The continuation recipe replicated against the two fixed simulator rivals.** G scored 67.69% vs B's 63.32% (win 1, draw ½). Mean paired gain **+4.367 pp**, sample SD 0.504 pp. Marginal one-sided 95% t lower bound **+3.953 pp**, separately upper **+4.781 pp**. These are not endpoints of a two-sided 95% interval. Lower >0; upper is not below +2. All six signs positive (required ≥5). Recoding games ending at or after 6,960 ticks as draws still gives +3.728 pp. All [registered checks](../br_run/README.md) passed: `replicated=true`, `below_margin=false`, `review_mix=true`. This permits **review** of [FM01](../mix_panel/README.md), not scaling or selection.

## All primary starts

Per pilot per row: 5,952 starts, both seats, 124 maps, equal K2/R2 and random/authored weights. All counts W/L/D. The two opening columns use these same denominators, **not** the subset that ended by tick 600. Last two columns in percentage points, G minus B.

| Unit | B | G | B ≤600 | G ≤600 | Score | Late as draw |
|---|---|---|---|---|---:|---:|
| 27579 | 3657/2115/180 | 3894/1848/210 | 851/350/51 | 1023/297/74 | 4.234 | 3.553 |
| 30518 | 3749/2016/187 | 3968/1759/225 | 868/332/49 | 1032/288/76 | 3.999 | 3.839 |
| 38969 | 3678/2116/158 | 3904/1852/196 | 790/337/36 | 1089/322/65 | 4.116 | 4.015 |
| 30381 | 3687/2074/191 | 3908/1834/210 | 769/329/45 | 1040/301/75 | 3.873 | 3.713 |
| 38067 | 3709/2085/158 | 3967/1764/221 | 854/340/47 | 1041/315/87 | 4.864 | 3.461 |
| 38683 | 3625/2182/145 | 3901/1849/202 | 860/330/38 | 1058/296/56 | 5.116 | 3.789 |
| All 35,712 each | 22105/12588/1019 | 23542/10906/1264 | 4992/2018/266 | 6283/1819/433 | 4.367 | 3.728 |

G had more early wins **and fewer early losses in every unit**. Descriptively, ½ × change in (wins − losses) / starts contributes +2.086 pp through tick 600, +1.642 at 601–6,959 and +0.638 thereafter. Fewer games reached the last phase (14,522 → 13,004), but slightly more timed out (114 → 128). This decomposition does not show what would happen if the policy played a different opening.

## Rival guards and matched comparison

Changes in pp. Both primary rivals must be positive. For **each** rival, the late-rate increase must be ≤5 and timeout increase ≤1. All pass.

| Rival | Starts per pilot | Score | Late as draw | Late rate | Timeout rate |
|---|---:|---:|---:|---:|---:|
| K2 | 17,856 | +3.985 | +3.416 | −3.954 | −0.034 |
| R2 | 17,856 | +4.749 | +4.041 | −4.547 | +0.112 |
| 70B | 5,952 | +4.192 | +3.402 | −3.209 | +0.017 |
| S2 | 5,952 | +5.427 | +4.435 | −4.906 | −0.034 |

On blocks 0,1,6,7 only, the named descriptive secondary is **−0.248 pp**: +4.809 vs the two relatives minus +5.057 vs K2/R2 on those same fixtures. Not equivalence. Across all primary blocks: random +4.595, authored +4.139; physical seats 0/1 +4.371/+4.363 pp.

## Evidence and limits

- [Contract](../br_run/README.md) and [amendments](../br_panel/README.md) frozen at `113afa69`, pins `cc931493`. Step 0 endpoints and excluded canary not scored here. [Training replay](training.json) and [endpoint identities](endpoints.json) sealed in `666baa58`. Six 245.76M-decision raw continuations from one 142B EMA, zero added delay both sides, repeat four, FP32. 1,357,004 matches, 1,287,508 witnessed at rollout boundaries. Last-forward counters report ≥508,530 dropped entity rows, not a census of samples or games.
- Panel release `7a7f6550`. Invocation `0c8efdec69c74ae399e20b32f0e7037e`, 19:22:40–20:32:52 ET, successful exit. 28 unscored device parity checks, 384 × 248 = 95,232 scored games on 8,928 worlds: 71,424 primary plus 23,808 kin. Receipt and summary digests recorded outside the run before readout. Official CPU verification (96.495 s) and [independent reconstruction](panel.json) (2.764 s) passed. The latter reproduces canonical summary bytes from raw records with the external endpoint seal. Neither replays the GPU or proves delivered packet timing.
- The t approximation uses **six** roughly independent unit differences including fixture noise. Each varies seed, kit table and evaluation draws; see [worker stream caveats](../br_panel/README.md). The rivals are fixed, historically in the pool, **not unseen**. The result bundles additional training, optimizer restart, adapting a D9-trained parent to D0, table exposure and raw vs EMA. It does not isolate any mechanism. No responsive human, unseen population, deliberate counterplay or fair live visibility test. The [unresolved parent lineage](../archive_lineage/README.md) keeps this branch development-only.

## Independent challenge (post hoc, not gates)

A separate reviewer rebuilt all 384 assignments, raw hashes, clocks and contrasts without importing the project. Every seed × primary rival × stratum cell was positive (minimum +1.78 pp). World-weighted G−B was +4.81 pp on 936 worlds using the 13 maps excluded from continuation, +4.29 on 8,287 worlds without either role's training kit multiset in that role's table column, and +5.19 on the intersection (874). These are **not** maps or opponents withheld from the entire lineage. None of the 8,928 worlds had matching kits even ignoring slot order; [QM01](../mirror_cpu/README.md) is a different, exact-mirror diagnostic.

Don't shrink the next screen based on 0.504 pp SD. K2 and R2 unit gains had SDs of 1.07 and 1.28 pp and happened to correlate −0.64 across just six units. The descriptive SE using 72 blocks is 0.30 pp vs 0.21 across units. Blocks do not replace independent training seeds.
