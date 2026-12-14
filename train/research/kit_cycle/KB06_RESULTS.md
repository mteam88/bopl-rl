# KB06 · More Bow casts after Drill did not improve full games

Adding one Bow request at the first eligible inactive Drill sample changed terminal score by **−0.37 ± 0.71 percentage points** across 2,976 fresh paired starts. The interval includes a small gain and a loss. Keep the original student. This intervention gives no basis for rewarding more presses or choosing winners as training labels.

[Protocol](KB06.md) · [Full report](kb06_report.json) · [Order contrasts](kb06_order.json) · [Exploratory release counts](kb06_release.json)

| Arm | Wins / losses / draws | Wins / losses through tick 600 | Arrows / lethal hits |
|---|---:|---:|---:|
| Original | 1,940 / 1,014 / 22 | 905 / 385 | 6,157 / 183 |
| Add Bow | 1,929 / 1,025 / 22 | 891 / 396 | 6,513 / 173 |

All 5,952 games reached a result without a timeout. Endings through tick 600 contributed −0.42 ± 0.41 points of the change. Recoding endings at or after tick 6,960 as draws gave −0.34 ± 0.70. Against DC01 broad 12881 the full change was −0.37 ± 1.09 and against R2 it was −0.37 ± 0.90, each over 1,488 starts. Widths are 1.96 paired map standard errors across 124 maps, holding the actors fixed. The primary uses all starts and half credit for draws. Subgroups and time cuts are descriptive.

## When the request mattered

Drill alone opened by tick 300 on 887 starts. The window ended before the first inactive sample in 325 and ownership became ambiguous in 13. Of the remaining 549, Bow lacked a ready timer in 73, was already requested in 56 and could not be added in 24. A single legal change occurred in 396 starts. The other 2,580 pairs reproduced exactly. Among edits, 54 outcomes improved, 65 worsened and 277 tied. Bow activated in 366 edit windows.

| Slot order | Starts | Drill opened | Edited | Bow activated at edit |
|---|---:|---:|---:|---:|
| Drill before Bow | 1,488 | 737 | 317 | 297 |
| Bow before Drill | 1,488 | 150 | 79 | 69 |

Moving Drill earlier was associated with +39.45 ± 3.98 points in sole Drill openings, +15.99 ± 2.43 in eligibility and +15.32 ± 2.43 in edited Bow activations. The difference in terminal effects was −0.13 ± 1.31. The order strongly changes which opportunities arise. There is no clear evidence that the extra request pays off in either order.

## Release timing from the recorded inputs

In all 395 edited pairs with both next decisions present, the Bow button had to come up in the changed arm and was free in the original. Of 366 immediate casts, 365 had a next decision. All 365 supplied nonzero aim on release and 336 changed it from the press. Across the first 24 ticks starting with the edit, the changed arm fired 363 arrows and the original fired 30. Each recorded two lethal arrow hits. These are window counts and cannot identify the arrow responsible for a hit.

All 363 arrows in that window in the changed arm appeared two decisions after the edit. On 318 the sampled aim then differed from the release input. The simulator [updates aim before recording release](../../../native/src/rollout/mod.rs#L32871) and [uses the stored direction at firing](../../../native/src/rollout/mod.rs#L33064). Changing just the press can leave the next decision in control of the shot. Test release aim separately on fresh natural casts. Recoil, player motion and cover can all affect the result.

## Receipts

Service bopl-kb06, release f1fb5eb4, Dec 14 2026 06:45:09–07:41:13 ET, invocation `eb6c27b2663d484b9fbf0d3c122cb295`. Native replay of all 24 archives, the independent CPU reader and separate raw reviews agreed on the interventions, outcomes and map pairing. Native replay uses saved packets and does not regenerate the model logits. This is a local simulator test with two fixed rivals.

From repository root use the artifact venv on CPU 5 at nice 19, one thread, CUDA hidden, TF32 disabled, no inherited BOPL variables.

```sh
d=train/research/kit_cycle
P=4131cba7a2326514c049c87e5ecb2fe2cc85d25436ce6bca0ee827b5500f5760
C=c4afe984b4b55a2fc3ec46befd25997e0c149ce02e1829476ad9505afd49bcac
python -B "$d/kb06.py" verify "$P" "$C"
python -B "$d/check_kb06.py" "$P" "$C"
python -B "$d/kb06_order.py" "$P" "$C"
python -B "$d/kb06_release.py" "$P" "$C"
```

Report SHA-256 `8f671a29b2b3ee46000f1475fc13efd55f7133817b1b3d199436a7f9db40f9f3`. Order SHA-256 `a24257d6613b2361bd86446e0eb2a497f35e3ff936977ccc6393a4728625b8e0`. Exploratory release SHA-256 `869c13c8066b14bfaeab3d618421ceb68fd3547b578c50a779ae83f3ca8138fc`.
