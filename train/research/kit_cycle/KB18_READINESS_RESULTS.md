# KB18 · The bot responds to Beam readiness

**Showing Beam as ready increased the probability of requesting it by 14.10 ± 3.45 percentage points** at the first eligible ready decision after Roll. The response was similar against both rivals. The estimated probability with the real timer was 21.57%, compared with 7.47% when showing the preceding timer. This is a change in the bot's computation. In the [separate game test](KB18_RESULTS.md), forcing the request when it sampled no ability failed to improve score.

[Design](KB18_READINESS.md) · [Full estimates](kb18_readiness.json) · [Code](kb18_readiness.py)

## Population

Of 2,976 assigned openings, 486 reached the first eligible decision on 98 maps. All 486 had full button legality one decision earlier and unambiguous owned slots in both frames. All 104 natural ability requests at that decision included Beam. The other 382 starts exactly matched the edits. We did not select on the current draw for the main comparison.

| Rival | Assigned | Candidates / maps | Beam requested | No ability | Ready minus unready on later frame | On earlier frame |
|---|---:|---:|---:|---:|---:|---:|
| Both | 2,976 | 486 / 98 | 104 | 382 | +14.10 ± 3.45 | +12.88 ± 3.69 |
| DC01 broad 12881 | 1,488 | 292 / 83 | 54 | 238 | +14.06 ± 4.07 | +12.35 ± 3.97 |
| R2 | 1,488 | 194 / 59 | 50 | 144 | +14.15 ± 6.12 | +13.69 ± 6.32 |

In the 382 openings where no ability was sampled, the mean natural Beam probability was only 1.16 ± 0.68%, and displaying the actual ready timer added 1.16 ± 0.68 points. This subset selects on the draw. It cannot show that the bot failed to recognize a profitable move.

## What changed between the two decisions?

Each query uses the frame's own incoming memory and legal mask. Swap only four Beam timer values between the adjacent frames. Beam request probability rose from 1.04% to 21.57% during natural play. At the earlier frame, showing the later timer gave 13.93%. Averaging the two timer comparisons within each opening divides the total change into a timer component and the remaining differences in observation and memory. The absolute effect at the later frame averaged 14.10 ± 3.45 points, so opposite signs did little to cancel the mean.

| Request | Natural change | Timer contribution | Remaining contribution |
|---|---:|---:|---:|
| Beam | +20.52 ± 5.01 | +13.49 ± 3.21 | +7.03 ± 2.44 |
| Any ability | +20.33 ± 4.98 | +13.40 ± 3.19 | +6.93 ± 2.42 |

The substituted timer can conflict with other inputs. No synthetic observations or memory updates entered play. The other inputs still matter, and the comparison does not identify which ones account for the remaining change. The actor stays unchanged. Next [separate current observation, past actions and memory](KB18_CONTEXT.md).

## Verification

Design e66a5595, implementation 03e2576b. Five synthetic tests passed, including repetition on CPU 5. An independent synthetic challenge checked 9,936 probabilities and 240 estimates and widths. Replay from reset matched 417,452 live pilot packets, telemetry, natural logits and memory at the captured frames. A separate calculation matched all 39 counts and 120 estimates with widths. An independent native replay of DC order 0 matched 34,928 live packets and 392 probabilities from 49 candidates within 2 × 10⁻²⁴. Widths are 1.96 paired standard errors over all 124 map clusters including empty maps, conditional on these policies. Offline simulator only.

With [KB18 seals C and S](KB18_RESULTS.md#verification) in the original guarded CPU environment, use kb18_readiness.py replay C S /tmp/FRESH/replay, externally hash its complete.json as H, then use kb18_readiness.py score C S /tmp/FRESH/replay H.

- Replay `/tmp/kb18-close.5kJhAYnq/replay` H `3ba1b5bbb82ab5bf1209b3bf567377a9548885e547af1174b2fc2858c35c0ec1`
- Report `2828535ffd64306bcac415eba9df192d44da4c163c868f351a8267e622fb4587`
- Independent native check `e5fcd11a300b2e1e1c16d1ca3691f98b4679cbd87e31c5214c884401dba2b5ad`
