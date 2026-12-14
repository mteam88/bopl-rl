# KC13 · Mixed practice beat ordinary training. Extra Drill practice gave no clear gain

The mixed bot scored **71.08%**, gaining **4.81 ± 0.84 percentage points** over matched ordinary RL, **3.99 ± 0.83** over the KC08 student and **3.01 ± 0.88** over the merged Roll and Bow specialists. Its gain over the midpoint of its own weights and the founder's was **2.37 ± 0.87**. The targeted bot gained **1.49 ± 1.07** over its corresponding midpoint. For each bot, the only failed qualification rule was the three-point minimum against its own midpoint. **Neither qualified.** Keep the live policy unchanged.

[Design](KC13.md) · [Decision rules](KC12.md#decisions) · [Training exposure](KS07_RESULTS.md) · [All 107 groups](kc13_score.json) · [Timing and order contrasts](kc13_phases.json)

## Did extra practice help when Drill came before Bow?

Targeted moved 24 of 256 training rows from Roll to these three Bow orders. Its primary gain over mixed was **+0.29 ± 1.96** across 2,976 fresh starts per actor. It missed the two-point minimum and positive lower bound. The mean was positive against DC01 broad 13137 (+1.04 ± 3.00) and negative against K2 (−0.47 ± 2.84), with 1,488 starts each. Targeted also missed the positive overall requirement (−0.66 ± 1.02). Roll (−0.76 ± 1.54) and Bow-before-Drill (−0.40 ± 2.11) stayed within the two-point loss limit by point estimate.

The [earlier slot finding](KC11_RESULTS.md#where-to-test-next) repeated with the same KS06 weights against new opponents. KS06 mixed beat its founder midpoint by +5.48 ± 2.40 with Bow earlier and +0.99 ± 2.22 with Drill earlier. Finishes through tick 600 contributed +5.21 ± 2.22 to that difference. Extra practice showed no clear advantage for one order over the other.

| Difference between orders, paired within map | Both rivals | DC01 broad 13137 | K2 |
|---|---:|---:|---:|
| KS06 mixed vs its midpoint, Bow earlier minus Drill earlier | +4.49 ± 3.36 | +5.88 ± 4.43 | +3.09 ± 4.23 |
| Targeted vs mixed, Drill earlier minus Bow earlier | +0.69 ± 2.76 | +2.12 ± 4.15 | −0.74 ± 4.11 |

## Scores and retention

Each actor played 27,776 offline games on the same 3,968 worlds. Roll / Beam / Platform and Bow / Mjolnir / Drill each had 5,952 starts, 992 per slot order. Other kits had 3,968. Overall weights these families equally, with draws scoring half. The unweighted win, loss and draw counts cover all 15,872 starts. Brawl adds 11,904 starts including 1,984 in the original order. Scores are percentages.

| Actor | Roll | Bow | Other | Overall | W / L / D | Original Brawl | All Brawl |
|---|---:|---:|---:|---:|---|---:|---:|
| KS07 mixed | 80.72 | 72.34 | 60.17 | 71.08 | 11401 / 4278 / 193 | 75.73 | 74.38 |
| KS07 targeted | 79.96 | 72.28 | 59.00 | 70.41 | 11305 / 4372 / 195 | 76.61 | 74.32 |
| KS07 ordinary | 74.93 | 64.33 | 59.53 | 66.26 | 10521 / 5091 / 260 | 74.80 | 73.30 |
| Founder + mixed midpoint | 78.60 | 69.14 | 58.39 | 68.71 | 11001 / 4653 / 218 | 73.36 | 71.92 |
| Founder + targeted midpoint | 77.60 | 69.56 | 59.60 | 68.92 | 11005 / 4629 / 238 | 74.75 | 71.92 |
| KS06 mixed | 81.59 | 70.93 | 58.15 | 70.22 | 11287 / 4389 / 196 | 76.13 | 74.00 |
| Founder + KS06 mixed midpoint | 77.81 | 67.69 | 59.82 | 68.44 | 10925 / 4730 / 217 | 74.19 | 71.88 |
| KS06 Roll + Bow midpoint | 77.55 | 67.87 | 58.78 | 68.07 | 10870 / 4767 / 235 | 72.86 | 71.77 |
| KC08 student | 76.04 | 67.49 | 57.71 | 67.08 | 10724 / 4930 / 218 | 68.42 | 66.57 |
| KC05 | 71.24 | 61.68 | 56.79 | 63.24 | 10016 / 5559 / 297 | 74.09 | 69.70 |
| BR01 founder | 72.51 | 62.76 | 56.94 | 64.07 | 10173 / 5423 / 276 | 69.41 | 67.74 |

| Reference | Mixed | vs DC | vs K2 | Targeted | vs DC | vs K2 |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | +4.81 ± 0.84 | +6.26 ± 1.32 | +3.36 ± 1.21 | +4.15 ± 1.09 | +4.75 ± 1.49 | +3.55 ± 1.44 |
| KC05 | +7.84 ± 0.95 | +10.34 ± 1.42 | +5.34 ± 1.19 | +7.18 ± 1.01 | +8.83 ± 1.47 | +5.52 ± 1.37 |
| Own founder midpoint | +2.37 ± 0.87 | +2.84 ± 1.31 | +1.90 ± 1.14 | +1.49 ± 1.07 | +1.80 ± 1.46 | +1.19 ± 1.29 |
| KC08 student | +3.99 ± 0.83 | +5.19 ± 1.38 | +2.79 ± 1.21 | +3.33 ± 1.05 | +3.69 ± 1.54 | +2.98 ± 1.30 |
| KS06 mixed | +0.85 ± 0.83 | +1.10 ± 1.29 | +0.60 ± 1.05 | +0.19 ± 0.96 | −0.41 ± 1.35 | +0.79 ± 1.13 |
| KS06 Roll + Bow midpoint | +3.01 ± 0.88 | +4.06 ± 1.30 | +1.96 ± 1.33 | +2.35 ± 0.96 | +2.55 ± 1.37 | +2.15 ± 1.25 |

Differences are candidate minus reference in percentage points, with 7,936 overall starts per rival. Both candidates beat the founder on both target families and cleared all retention thresholds against founder and ordinary. Against ordinary, mixed gained +0.64 ± 1.75 on unrelated kits, +0.93 ± 2.34 on original Brawl and +1.08 ± 1.07 across Brawl orders. Targeted changed those scores by −0.53 ± 1.94, +1.81 ± 2.36 and +1.02 ± 1.11. The retention rule uses means. A loss over two points on unrelated kits remains plausible for targeted.

## When games ended

Each phase shows the contribution from finishes in that tick range, retaining every start in the denominator. The final column scores finishes from tick 6,960 as draws. These checks leave the decision unchanged.

| Comparison | Through 600 | 601–6,959 | From 6,960 | Late as draw |
|---|---:|---:|---:|---:|
| Mixed vs ordinary | +2.93 ± 0.65 | +1.54 ± 0.67 | +0.35 ± 0.45 | +4.47 ± 0.79 |
| Mixed vs midpoint | +1.65 ± 0.56 | +0.46 ± 0.65 | +0.25 ± 0.49 | +2.11 ± 0.74 |
| Targeted vs ordinary | +2.59 ± 0.67 | +1.18 ± 0.77 | +0.38 ± 0.47 | +3.77 ± 0.94 |
| Targeted vs midpoint | +1.14 ± 0.66 | +0.04 ± 0.73 | +0.32 ± 0.45 | +1.17 ± 0.93 |
| Targeted vs mixed, Drill earlier | +0.27 ± 1.61 | −0.07 ± 1.63 | +0.08 ± 0.43 | +0.20 ± 1.90 |

## What to test next

**Exploratory.** On Roll, mixed gained +6.99 ± 3.40 over its founder midpoint against the exact counter (1,488 starts), but only +0.50 ± 1.49 against random opposing triples (4,464 starts). On Bow the corresponding gains were +1.98 ± 3.20 and +3.61 ± 1.73. The opponent sets differ. These comparisons cannot identify a cause. Test whether redistributing the same Roll practice rows to cover more opposing abilities per slot order improves play against unfamiliar triples, keeping the counter quota and matched controls.

## Verification

Release d8618b7f, bopl-kc13 invocation `411b680533f54b7a8b29f92bb84de0c2`, Dec 14 2026 14:41:11–17:34:45 ET. KC12 remains sealed. KC13 used fresh streams exclusively. Both seats reacted throughout with one native actor each, D0 repeat four, FP32 and temperature one. The registered CPU checks and independent raw review agreed on 1,232 batches, 13 parity checks, 305,536 games, 7,062 paired estimates and six order contrasts. Widths are 1.96 paired standard errors over 124 maps. These estimates condition on one KS07 training seed and two simulator rivals. Human performance and independent retraining remain untested.

Use the [registered CPU commands](KC13.md#release) with these SHA-256 values.

- Training T `4f5e7ce5a578f0b1a3753709b5c4bc5757a05f4516999d47b4ace4705c4848e8`
- Plan P `b2104eee1663f35d163e29573e3c7f753d6c3d2e9d4c53b7f7db312b29cce99b`
- Receipt R `e350bc7799e2dea6a5d570e85fdc3b3d974b78c956afe20257a29767d846949b`
- Score S `b1a78cb7165a90b4594db76752503451789b439fa4687a23dca4ca504bd2b50a`
- Phases `97fafa3eacdc34212ffff0cd0cd07822ab57cad4229c636dc9f4bfb039082678`
