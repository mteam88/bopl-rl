# KB13 · Opposing kits changed when the bot acted

**The registered early score test failed.** Switching from random opposing kits to Grenade / Dash / Missile changed the mixed bot's advantage over its founder midpoint by **−0.50 ± 1.86 percentage points** through tick 600. The lower bound had to exceed zero. Both rival estimates were negative. Keep the policy unchanged. The [KC13](KC13_RESULTS.md) exploratory full-game difference remains open. [KC14](KC14.md) will check it on fresh games under its existing rules.

## Paired openings

The [registered panel](KB13.md) used 248 world seeds on 124 maps, both seats, six orders of Roll / Beam / Platform and two fixed rivals, DC01 broad 12881 and R2. Each pilot got the same 2,976 starts under each opposing kit condition, for 17,856 openings. One native policy per seat, both reacting at zero delay and repeat four. The two kit conditions shared sampling streams. The random triples excluded 290 training multisets. All widths are 1.96 paired standard errors across maps, conditional on these policies. Secondary comparisons are descriptive.

Early score is 50 × (wins − losses) / all starts. Draws and games still going at 600 contribute zero. Blend is the float32 midpoint of KS07 mixed and the founder. Ordinary is matched RL.

| Opposing kit | Pilot | W / L / D | Ongoing | Early points | Roll / Beam / Platform first | No activation |
|---|---|---:|---:|---:|---:|---:|
| Random | Mixed | 807 / 153 / 4 | 2,012 | 10.99 | 2,266 / 406 / 141 | 163 |
| Random | Blend | 764 / 186 / 5 | 2,021 | 9.71 | 2,176 / 493 / 125 | 182 |
| Random | Ordinary | 652 / 202 / 8 | 2,114 | 7.56 | 1,950 / 637 / 151 | 238 |
| Counter | Mixed | 430 / 92 / 9 | 2,445 | 5.68 | 1,520 / 352 / 179 | 925 |
| Counter | Blend | 402 / 110 / 11 | 2,453 | 4.91 | 1,588 / 311 / 135 | 942 |
| Counter | Ordinary | 267 / 110 / 16 | 2,583 | 2.64 | 1,557 / 391 / 138 | 890 |

| Mixed minus blend | Starts per pilot per condition | Random | Counter | Counter minus random |
|---|---:|---:|---:|---:|
| Both rivals | 2,976 | +1.28 ± 1.48 | +0.77 ± 1.02 | −0.50 ± 1.86 |
| DC | 1,488 | +1.41 ± 1.89 | +0.77 ± 1.57 | −0.64 ± 2.56 |
| R2 | 1,488 | +1.14 ± 2.32 | +0.77 ± 1.40 | −0.37 ± 2.84 |

Mixed led ordinary by +3.43 ± 1.74 on random and +3.04 ± 1.24 on the counter. For the primary contrast, seat 0 gave +1.61 ± 2.40 and seat 1 gave −2.62 ± 2.41. All six order estimates included zero within their widths. [All counts and contrasts](kb13_report.json) include each order, seat and rival. The large unfinished fraction and different opponents limit what this says about KC13.

## What changed before either side acted?

The [prespecified reset check](KB13_CUES.md) reproduced all 17,856 initial pilot packets exactly. The only changes in actor-visible inputs were the three opposing slot rows. Every legal mask matched. Exchanging these rows reproduced the entire button probability change on either background. This identifies the rows collectively. They include more than ability IDs.

| Pilot | Mean total variation in button probabilities, points | Change in probability of any ability, points | Ability bits changed | Jump changed | Angle changed | Hold changed |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 3.23 ± 1.86 | +0.38 ± 0.66 | 15 | 83 | 2,776 | 0 |
| Blend | 3.07 ± 1.77 | +0.52 ± 0.80 | 18 | 79 | 2,764 | 0 |
| Ordinary | 4.01 ± 2.08 | +0.26 ± 0.67 | 13 | 117 | 2,585 | 0 |

Per 2,976 pairs. Mixed minus blend in total variation was +0.16 ± 0.47 points. Mixed alone measured 2.93 ± 1.89 on DC starts and 3.53 ± 2.15 on R2 starts. [Full sensitivity report](kb13_cues.json).

Exploratory check with identical sampled buttons and hold in both conditions found a changed angle in 2,678/2,878 mixed pairs, 2,667/2,879 blend and 2,462/2,846 ordinary. Median absolute circular changes were 105.9°, 110.1° and 80.5° respectively. All these pairs had two directional codes. [The encoding](../../bopl_puffer.h#L934) reserves zero for neutral and uses 255 directions. These are sampled differences under shared draws. They do not measure a preferred heading or show that aim caused later behavior.

## When did the opening change?

In the registered mixed minus blend comparison, swapping in the counter changed Roll openings by −5.31 ± 2.91 points, Beam by +4.30 ± 2.01 and Platform by +0.94 ± 1.38. The change for two or more pressed timer-ready slots at first activation was +9.64 ± 3.31. Roll winning such a contest rose by +4.47 ± 2.05 per 100 starts. Across all pilots and conditions the earliest pressed ready slot fired in 5,440/5,463 contests. The [simulator](../../../native/src/rollout/mod.rs#L12407) advances timers before scanning slots. The recorded flags precede a four-tick window and the telemetry can cover more than one body.

**Exploratory timing split.** There were 949 starts with an ability request by tick 120 and zero first activations by then. All 14,516 first activations were single, with matching controller IDs, a pressed activating button and an unlocked button choice. Roll was the only opener through 240. Repeated means the same ability bit was down on the previous decision.

| Pilot | Requested by 240 | Roll first by 240 | Roll first after 240 | Roll first on repeated bit | Still playing at 600 with no ability request |
|---|---:|---:|---:|---:|---:|
| Mixed | 1,867 → 984 | 1,860 → 964 | 406 → 556 | 54 → 11 | 113 → 898 |
| Blend | 1,809 → 1,228 | 1,798 → 1,189 | 378 → 399 | 196 → 43 | 144 → 917 |
| Ordinary | 1,527 → 1,200 | 1,512 → 1,157 | 438 → 400 | 201 → 78 | 177 → 864 |

Random → counter per 2,976 starts. The mixed minus blend change for requests by 240 was −10.15 ± 3.53 points. For Roll first it was −9.64 ± 3.50 through 240 and +4.33 ± 2.30 later. Thus an early drop in requests preceded the shift toward contests. The split cannot establish that waiting helped.

**In all 898 ongoing counter openings without a mixed ability request, Roll's timer was ready and all 16 button codes were legal for 119 decisions.** All had such a window by 240. These checks do not guarantee castability. The incidence rose +26.38 ± 4.51 points over random across all starts, with a similar change for blend (+25.97 ± 4.50) and ordinary (+23.08 ± 4.37). The mixed minus blend difference in changes was +0.40 ± 2.41.

* Against DC, mixed went from 38 to 251 such openings per 1,488 (+14.31 ± 3.63 points). Against R2 it went from 75 to 647 (+38.44 ± 7.31). Rival panels used different seeds and random kits.
* In 736 of those 898 counter openings the rival also had no activation. In 398 of the 736 the rival did request an ability, all against R2. The tapes lack rival timer flags.

[Exploratory counts and uncertainty](kb13_timing.json). The next diagnostic should hold the recorded history fixed near Roll readiness and test how changing only the visible opposing slots changes the probability of requesting an ability. This would distinguish current cues from the joint response already present in the history. No reward change, forced cast, promotion or human inference.

## Verification

Release b1cdea5a, bopl-kb13 invocation `ad873e2f47db48d5a8ee017873cd9e50`, Dec 14 2026 19:41:49–19:57:17 ET, zero restarts. After external sealing, `kb13.py verify P C` replayed native packets and `check_kb13.py P C` independently reconstructed the panel. Separate raw review matched all 72 archives, five parity records, 2,433,618 live decision windows, 1,452 pilot statistics and 2,178 paired estimates within 4e-15. Replay does not reconstruct policy logits. After these checks, `kb13_cues.py P C` and `kb13_timing.py P C` each reproduced byte-identical JSON twice. Independent tape readers confirmed the initial packets' differences, timing, ready windows and angle counts. All 21 CPU tests passed.

- P `5714795d44c2d99f90f98ab8ac5aa20a6e4648cc9979b62cc45d6e922810fdff`
- Physical plan SHA-256 `ac0397c1c99358f80502739e6cbe37227499b662ca928e7109832df929865eea`
- C `aefdd5c2a7ebde0460fb3221167035d219b554c0efb136ef86a725a1aeb306e1`
- Report SHA-256 `af5c109bab5e5e2a49b78373a17507789572c27130474e3bdc8c83ee532744d5`
- Reset check SHA-256 `6166e59f2f0f979f1fefec33246ee5ce5fb90c8a8343fb91efd7d76603e3f955`
- Timing SHA-256 `8701abe89221bd20b9f33958f58f5b54e92a845148e25a0467dd9469872be103`
