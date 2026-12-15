# KC17 · Does broader practice transfer to unfamiliar opposing kits?

Freeze the assignment and scoring rules before [KS10](KS10.md) training. The [CPU design](kc17_design.py) and [paired scorer](kc17_score.py) never launch games or read KS10. This document authorizes no reservation. A separate release needs verified training, controls, complete runners, independently reconstructed raw results, preflight and registered pins. Do not reuse an interrupted panel.

## Main panel

Use the [KC14 assignment](KC14.md#assignment) with base 652000000, target partitions 652100000 and 652100001, 290 excluded defender multisets and 13 pilots. In order they are founder, ordinary, mixed, standard, kc05, student, prior, previous, higher, original, pair, blend and stdblend. Ordinary, mixed and standard are KS10 endpoints. Prior and previous are KS07 and KS08 mixed. Higher and original are KS09 mixed and standard. Pair is the KS06 specialist midpoint. Blend and stdblend are float32 midpoints of the founder and the corresponding KS10 mixed and standard actors. Use the unchanged KC16 founder, KC05 and KC08 student.

Use one native actor per seat, both reacting with zero added delay, repeat four, FP32 at temperature one, no pickups or action flags, 240 warmup ticks and a 10,800 tick clock. Use DC01 broad 13137 on even blocks and K2 on odd. Writer 112 except K2 at 16. Keep both seats on all 124 maps and share each target and Brawl world across six orders. Exclude parity checks against founder in pilot then rival order from 652500000 in steps of 1000.

| Per actor | Starts | Contribution |
|---|---:|---|
| Roll random | 4,464 | Half of primary |
| Bow random | 4,464 | Half of primary |
| Own counter | 1,488 per target | Included in overall |
| Other kits | 3,968 | One third of overall |
| Brawl | 11,904 including 1,984 original | Separate retention tests |

Main assignment SHA-256 `a383e46ebc23eb7430f5f0cc82b1a1aa72b6c9b42095fa66b703e32f9512dff1`. Require 3,968 distinct worlds, 1,456 batches, 27,776 starts per actor and 361,088 games. The 15,872 overall starts weight Roll, Bow and other kits equally.

## Displaced matchups

Use separate storage and receipt for all 48 batches because their names also occur in main. Only KS10 mixed and standard play. Use base 653000000 plus 1000 × (20i + b), target i in Roll then Bow order and block b in DC then K2 order. Each target faces the other target's recorded counter in the original order. Roll faces [4,2,30] and Bow faces [3,2,10]. Use identical game settings. Both seats and all six orders give 1,488 starts per actor, target and rival. Exclude separate parity checks from 653500000 in steps of 1000.

Displaced assignment SHA-256 `59a430f475a77e403ac14a7616a64f0aff4a723faadae0690db81a646832279c`. Require 496 distinct additional worlds, 5,952 starts per actor and 11,904 games. No pooling with main. A loss greater than two points against standard on either displaced target, pooled across rivals, vetoes qualification.

## Scoring and checks

Apply the [frozen KS10 rules](KS10.md#frozen-decision). A win scores one and a draw scores half. Compute all differences within map and show 1.96 paired standard errors over 124 maps. Each rival has 2,232 random starts per target. On 62 maps it has 12 each and on 62 maps it has 24 each. Compute each target mean over its starts, then average both means and their signed map residuals with equal weights before computing the width. This preserves pairing even when the two counter partitions differ. Use integer comparisons for balanced lower bounds and thresholds. The score without counters gives one third each to random Roll, random Bow and other kits.

Keep both panels separate through closure and independent raw verification. The 36 main checks and two displaced checks must all pass. Preserve every failure. Only mixed is eligible. Independent retraining and fresh games are required for confirmation. Report phase contributions, late finishes as draws, seat and rotation results, rival effects, and [other-kit retention](KC_RETENTION.md). No human strength inference.

From the root use the artifact Python with -B, one thread, CUDA hidden, TF32 off and no inherited BOPL variables. Run `kc17_design.py` and `test_kc17_design.py`. Four tests cover assignment, full invented outcomes, thresholds and corruption. Separate CPU reconstruction matched both assignment digests and the prior KC16 fixtures. An independent synthetic challenge checked 5,780 estimates with widths and all 38 checks on invented games, including both panels and all 107 main and 46 displaced groups. These tests establish arithmetic and coverage only.

Independent review exposed an ordering issue. Sorting the keys while saving a score could reorder the list of failures on reload. The decision now sorts failures explicitly and verifies the full set of rule names. The repeat audit matched the sorted JSON round trip and all estimates within 7.2 × 10⁻¹⁵ points. A separate 60-digit calculation checked 35,631 threshold and random cases including equality at the lower bound.

- Assignment reconstruction script `2bb94b059c2d005e08430bf461bd015c5dfaf9c13508008f66ce77e9eefe56a2`
- Synthetic scoring audit `ad08494b34d8a696773b81a7fbba39f8318ed0d7715469042a260d8a06340703`
- Threshold audit `1f0a40e37660bf02aea9a3b2d84117f2b2ca4b03bd55d88814e95010e888bf61`
