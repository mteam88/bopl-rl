# KB18 · World inputs at first Beam readiness

**Geometry had the largest pooled estimate, but its lead was uncertain.** At first readiness after Roll, the change in geometry inputs contributed +1.70 ± 0.51 percentage points to Beam request probability, entity rows +1.55 ± 0.87, slime rows +1.34 ± 0.70 and remaining global and slot inputs −0.22 ± 0.21. The paired lead over entities was +0.15 ± 0.76 and over slimes +0.35 ± 0.70. Neither comparison establishes a unique leading cue. Against R2, entities had the highest point estimate.

This ends the input decomposition. The analysis concerns one frozen actor's sensitivity in the offline simulator. It gives no estimate of the benefit of pressing Beam. In the [separate game comparison](KB18_RESULTS.md), adding Beam with the original aim changed terminal score by −0.49 ± 0.66 points over 2,976 assigned pairs. Keep the actor unchanged.

[Design](KB18_WORLD.md) · [Full estimates](kb18_world.json) · [Scorer and replay](kb18_world.py) · [Parent result](KB18_FIELDS_RESULTS.md)

## What the comparison measures

The KS07 mixed actor played Roll / Beam / Platform against Grenade / Dash / Missile. Both seats, both offline rivals and all six slot orders are represented. The decision under study is the first eligible ready window after a natural Roll. The sample includes 104 Beam requests and 382 cases where no ability was sampled. Every eligible opening counts even if a block stayed unchanged.

The [earlier analysis](KB18_READINESS_RESULTS.md) measured a +20.52 ± 5.01 percentage point rise in Beam request probability between adjacent decisions. The Beam timer contributed +13.49 ± 3.21 points. The [context analysis](KB18_CONTEXT_RESULTS.md) separated action history and recurrent memory. The four groups below divide the remaining world contribution of +4.37 ± 1.53 points. All effects are in percentage points, with 1.96 paired standard errors over all 124 maps including empty maps, conditional on these policies.

* Geometry includes terrain, rays and the derived extension.
* Entities include object features and their relations to the two players.
* Slimes include body features and relative positions.
* Globals and slots cover the other world inputs, including opponent slot information and global counts.

These are groups of [input coordinates](../../bopl_rows_v4.h). Similar information can appear in several groups. A field swap may produce an inconsistent observation. Only natural packets entered the replay. None of the hybrid updates or actions carried into play.

| Rival | Eligible / assigned | Maps | Geometry changed | Entities changed | Slimes changed | Globals or slots changed |
|---|---:|---:|---:|---:|---:|---:|
| Both | 486 / 2,976 | 98 | 486 | 486 | 483 | 484 |
| DC01 broad 12881 | 292 / 1,488 | 83 | 292 | 292 | 291 | 291 |
| R2 | 194 / 1,488 | 59 | 194 | 194 | 192 | 193 |

### Signed contributions

| Request | Rival | Geometry | Entities | Slimes | Globals and slots |
|---|---|---:|---:|---:|---:|
| Beam | Both | +1.696 ± 0.509 | +1.551 ± 0.875 | +1.344 ± 0.704 | −0.217 ± 0.208 |
| Beam | DC01 broad 12881 | +1.508 ± 0.522 | +0.781 ± 0.486 | +0.931 ± 0.499 | −0.253 ± 0.174 |
| Beam | R2 | +1.979 ± 0.939 | +2.710 ± 2.065 | +1.965 ± 1.611 | −0.162 ± 0.459 |
| Any ability | Both | +1.691 ± 0.509 | +1.552 ± 0.875 | +1.338 ± 0.705 | −0.208 ± 0.207 |
| Any ability | DC01 broad 12881 | +1.499 ± 0.520 | +0.783 ± 0.489 | +0.921 ± 0.499 | −0.238 ± 0.169 |
| Any ability | R2 | +1.979 ± 0.939 | +2.710 ± 2.065 | +1.965 ± 1.611 | −0.162 ± 0.459 |

### Mean absolute contributions

| Request | Rival | Geometry | Entities | Slimes | Globals and slots |
|---|---|---:|---:|---:|---:|
| Beam | Both | 1.946 ± 0.524 | 2.078 ± 0.858 | 1.721 ± 0.714 | 0.488 ± 0.200 |
| Beam | DC01 broad 12881 | 1.648 ± 0.500 | 1.320 ± 0.454 | 1.229 ± 0.481 | 0.446 ± 0.149 |
| Beam | R2 | 2.394 ± 1.009 | 3.219 ± 2.039 | 2.460 ± 1.594 | 0.550 ± 0.447 |
| Any ability | Both | 1.941 ± 0.523 | 2.077 ± 0.859 | 1.715 ± 0.715 | 0.481 ± 0.199 |
| Any ability | DC01 broad 12881 | 1.639 ± 0.498 | 1.318 ± 0.456 | 1.221 ± 0.481 | 0.436 ± 0.144 |
| Any ability | R2 | 2.394 ± 1.009 | 3.219 ± 2.039 | 2.460 ± 1.594 | 0.550 ± 0.447 |

### Geometry minus each other contribution, paired by opening

| Request | Rival | Entities | Slimes | Globals and slots |
|---|---|---:|---:|---:|
| Beam | Both | +0.145 ± 0.761 | +0.353 ± 0.701 | +1.913 ± 0.560 |
| Beam | DC01 broad 12881 | +0.727 ± 0.510 | +0.577 ± 0.632 | +1.761 ± 0.602 |
| Beam | R2 | −0.730 ± 1.775 | +0.015 ± 1.412 | +2.142 ± 1.019 |
| Any ability | Both | +0.138 ± 0.762 | +0.353 ± 0.701 | +1.899 ± 0.557 |
| Any ability | DC01 broad 12881 | +0.716 ± 0.513 | +0.578 ± 0.632 | +1.737 ± 0.594 |
| Any ability | R2 | −0.730 ± 1.775 | +0.015 ± 1.412 | +2.142 ± 1.019 |

## Next hypothesis

The actor sees a changing scene through several groups of inputs. Choosing a single geometry threshold to force a press would overinterpret this result. A more direct question is whether the edited request needs its own aim. In [the native decoder](../../../eval/gpu_eval.py#L311-L333), the sampled button code selects the aim distribution. The KS07 mixed checkpoint has aim_ar 1 and aim_fourier 4. KB18 added Beam after decoding and therefore kept an aim drawn for a different action. [The simulator](../../../native/src/rollout/mod.rs#L13793-L13807) reads direction at Beam entry, and subsequent decisions can adjust it. This makes a paired [conditional aim test](KB19_DESIGN.md) possible. Nothing here establishes that the alternative is better.

## Method and verification

Design 2de137a9, code 125d0626. Four synthetic tests passed on CPUs 6 and 5. The registered analysis queried all 1,024 settings in each opening's original batch position. It averaged marginal effects over 24 orders of the four world groups at each of 64 outside settings. The sum at every setting recovered the world difference. The nested weights preserved the original allocation under each timer and overall. Absolute values were taken after averaging per opening. The paired contrasts share openings and are correlated.

[Atrey et al.](https://arxiv.org/abs/1912.05743) motivate testing interpretations of RL agents with controlled interventions. [Partition SHAP](https://github.com/shap/shap/blob/main/shap/explainers/_partition.py#L17-L35) discusses preserving a group's contribution under a hierarchy. Here the blocks were fixed from the input layout and enumerated directly. The [Faynt release](https://x.com/coatol5/status/2110093868658205184) and [paper](https://arxiv.org/abs/2610.02144) illustrate why predicting controls and winning games need separate checks, especially with unequal delays. They supply no local performance evidence.

Guarded CPU 5 replay on Dec 15 ran 12:13:16–12:22:29 ET. Independent reconstruction matched 107,136 assignment bytes, 417,452 live pilot packets, 486 openings, 124,416 previous probabilities, 132 previous estimates and widths, 21 counts and all 66 new estimates and widths within 1.4 × 10⁻¹⁵ points for the new effects. The independent R2 order 0 native replay matched 35,130 live pilot packets, 55,296 probabilities and 108 change flags on 27 openings exactly.

In the original guarded environment supply the sealed readiness, context and fields replay directories H, J and U in that order. Use `kb18_world.py replay H J U /tmp/FRESH/replay`, externally hash complete.json as V, then use `kb18_world.py score H J U /tmp/FRESH/replay V`.

- Replay `/tmp/kb18-world.m4rqlTi6/replay` V `5c9bd62e091fd3e7b1ccf82f233381960eae6fc70b29ac10acadb95596819f3d`
- Report `e1b027bd348b4daa485a677702115f0a4345ea09fecb3f5474d5e657375200a4`
- Independent recount script `634d2c8f91967eafd8910b0e48b6c8c935a727e8f1f99fe7b46873921e55f777`
- Independent native output `6d9040baaf2a3e489d992925ddb64edbfebf40556948fa43cb5a76c2ea915049`
