# KB18 · Which current inputs change the Beam decision?

**The bot's own ability state outside the Beam timer contributed +0.46 ± 0.15 percentage points** at first readiness after Roll. The much larger contribution came from the remaining world inputs, **+4.37 ± 1.53**. The sign was positive against both rivals. This broad block includes opponent abilities, entities, slimes, terrain, rays and derived geometry. The result leaves the specific cue unresolved.

[Design](KB18_FIELDS.md) · [Data](kb18_fields.json) · [Code](kb18_fields.py) · [Prior allocation](KB18_CONTEXT_RESULTS.md)

The four signed contributions below recover the +4.64 ± 1.71 points attributed to current observations outside the Beam timer and displayed actions. The clock changed on every opening and had very little effect. Player rows contributed −0.19 ± 0.56 on average, with an absolute effect of 1.31 ± 0.51. Their influence can run in either direction. Player information also appears elsewhere, including in body and relative position features.

## Same first-ready openings

Both rivals used Grenade / Dash / Missile. The pilot was KS07 mixed with all six Roll / Beam / Platform orders and both seats. No selection on the sampled request or subsequent play. Counts of changed blocks refer to at least one differing input between the two decisions. All effects use the entire eligible group, including unchanged blocks.

| Rival | Eligible / assigned | Maps | Own state changed | Players changed | Clock changed | World changed |
|---|---:|---:|---:|---:|---:|---:|
| Both | 486 / 2,976 | 98 | 486 | 485 | 486 | 486 |
| DC01 broad 12881 | 292 / 1,488 | 83 | 292 | 292 | 292 | 292 |
| R2 | 194 / 1,488 | 59 | 194 | 193 | 194 | 194 |

### Signed contributions

| Request | Rival | Own state | Players | Clock | World |
|---|---|---:|---:|---:|---:|
| Beam | Both | +0.459 ± 0.155 | −0.194 ± 0.560 | +0.005 ± 0.001 | +4.374 ± 1.534 |
| Beam | DC01 broad 12881 | +0.504 ± 0.209 | −0.380 ± 0.793 | +0.004 ± 0.002 | +2.967 ± 1.048 |
| Beam | R2 | +0.391 ± 0.221 | +0.087 ± 0.577 | +0.005 ± 0.002 | +6.491 ± 3.404 |
| Any ability | Both | +0.461 ± 0.155 | −0.196 ± 0.559 | +0.005 ± 0.001 | +4.373 ± 1.534 |
| Any ability | DC01 broad 12881 | +0.507 ± 0.209 | −0.384 ± 0.792 | +0.004 ± 0.002 | +2.965 ± 1.048 |
| Any ability | R2 | +0.391 ± 0.221 | +0.087 ± 0.577 | +0.005 ± 0.002 | +6.491 ± 3.404 |

### Mean absolute contributions

| Request | Rival | Own state | Players | Clock | World |
|---|---|---:|---:|---:|---:|
| Beam | Both | 0.525 ± 0.151 | 1.312 ± 0.507 | 0.005 ± 0.001 | 4.688 ± 1.526 |
| Beam | DC01 broad 12881 | 0.551 ± 0.201 | 1.487 ± 0.733 | 0.005 ± 0.001 | 3.216 ± 1.023 |
| Beam | R2 | 0.486 ± 0.211 | 1.048 ± 0.516 | 0.006 ± 0.002 | 6.904 ± 3.378 |
| Any ability | Both | 0.527 ± 0.151 | 1.310 ± 0.507 | 0.005 ± 0.001 | 4.686 ± 1.526 |
| Any ability | DC01 broad 12881 | 0.554 ± 0.202 | 1.484 ± 0.733 | 0.005 ± 0.001 | 3.212 ± 1.022 |
| Any ability | R2 | 0.486 ± 0.211 | 1.048 ± 0.516 | 0.006 ± 0.002 | 6.904 ± 3.378 |

### Contributions with the later timer minus earlier

| Request | Rival | Own state | Players | Clock | World |
|---|---|---:|---:|---:|---:|
| Beam | Both | +0.092 ± 0.279 | −0.135 ± 0.757 | +0.003 ± 0.002 | +0.174 ± 1.744 |
| Beam | DC01 broad 12881 | +0.188 ± 0.396 | +0.056 ± 1.080 | +0.003 ± 0.003 | +1.030 ± 2.095 |
| Beam | R2 | −0.054 ± 0.355 | −0.422 ± 0.914 | +0.002 ± 0.003 | −1.113 ± 3.420 |
| Any ability | Both | +0.095 ± 0.278 | −0.139 ± 0.757 | +0.003 ± 0.002 | +0.173 ± 1.745 |
| Any ability | DC01 broad 12881 | +0.194 ± 0.396 | +0.049 ± 1.079 | +0.003 ± 0.003 | +1.027 ± 2.095 |
| Any ability | R2 | −0.054 ± 0.355 | −0.422 ± 0.914 | +0.002 ± 0.003 | −1.113 ± 3.420 |

## Interpretation and verification

Each of 486 openings supplies 128 combinations of earlier and later inputs to the fixed actor. We averaged over all 24 orders of the four blocks within each of the eight timer, action and memory settings. Weighting the settings by their frequencies on the prior paths preserved the observation contribution at each timer for every opening. We computed absolute values after averaging within openings. Tables show percentage points with 1.96 paired standard errors over 124 maps including empty maps, conditional on the policies. Comparisons are correlated. The hybrid inputs can conflict. Only the original packets and recurrent state entered replay.

**Decision.** Keep native play and [reject the unconditional edit](KB18_RESULTS.md). Forcing Beam at readiness changed final score by −0.49 ± 0.66 points across the 2,976 assigned pairs. The current analysis adds no games or evidence of a strength gain. [Next isolate groups of world inputs](KB18_WORLD.md) before considering a fresh game intervention. Offline simulator only.

Design ab8d3e45. Four synthetic tests passed on CPU 6 and again on CPU 5. Guarded CPU 5 replay ran 11:25:10–11:27:54 ET on Dec 15. All 417,452 live pilot packets and all 15,552 prior context probabilities matched. An independent reconstruction regenerated 107,136 assignment bytes, recovered all openings and matched 21 counts, 60 prior and 72 new estimates with widths. Maximum discrepancy on new estimates and widths was below 1.8 × 10⁻¹⁵ points. An independent native replay of DC01 order 3 reproduced 34,947 live packets and exactly matched all 8,448 probabilities and 132 change indicators from 33 openings.

Use the original guarded CPU environment and the sealed [readiness](KB18_READINESS_RESULTS.md#verification) and [context](KB18_CONTEXT_RESULTS.md#verification) replay directories as OLD and CONTEXT. Run `kb18_fields.py replay OLD CONTEXT /tmp/FRESH/replay`, externally hash complete.json as U, then run `kb18_fields.py score OLD CONTEXT /tmp/FRESH/replay U`.

- Replay `/tmp/kb18-fields.OqzAOhzR/replay` U `74493766aaf3e9c44ac18a37569f9132db92c80a4788ed1218b9ae31bedc5263`
- Report `fc43c591b74cc0e223d39fff340cb983f14946fdca510a5ff6bbff172d8dedc2`
- Independent recount script `f0244bd58747510e3952acf6260bbd6158e9510e870eb6e7c4f9069ad3c0e566`
- Independent native output `8a87b5c5427f9ffe0e2707eb647de05473a1c8f92adbf77d2269e0ecf9155be4`
