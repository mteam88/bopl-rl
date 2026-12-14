# Matthew's sixteen combos · Full round robin and mirror follow-up

[Matthew's list](../../../native/data/lineups-matthew.txt) has 16 active triples. The bots kept the given slot order, including both Dash slots. Revival + Platform + Bow stays excluded because Revival has only partial simulator support. The [three highlighted loadouts](../../../native/data/lineups-matthew-focus.txt) are Dash + Dash + Meteor and the two Drill triples.

Both experiments compare the consolidated KC08 student and the KS04 ordinary RL bot on identical assignments against DC01 broad 13137 and K2. Both sides react every four ticks with zero added delay. Each pilot plays both seats on each of 512 starts per experiment. These are full offline simulator games with fixed policies. They measure how the bots use the chosen loadouts. They cannot establish human strength or prove that a particular sequence of abilities worked.

Scores are percentages with a half point per draw. Differences are student minus ordinary in percentage points, with approximate 95% margins from paired differences clustered by map. Each combo has 64 games per pilot, 32 per rival. The individual comparisons have wide intervals and no correction for testing 16 combos. Treat the rankings as leads for film review.

## [KM01](KM01.md) · Each combo against the whole list

The student scored 60.30% (589 wins, 378 losses, 57 draws) against ordinary's 60.60% (585/368/71). The difference was −0.29 ± 3.53 points across 124 maps. Recoding every game lasting at least 6,960 ticks as a draw gave −0.39 ± 3.07. The student scored 50.00% vs DC01 and 70.61% vs K2, ordinary 52.15% and 69.04%. The student's point estimate was higher on seven of sixteen combos.

The focus trio scored 61.72% vs 68.75% (−7.03 ± 7.99 across 192 games per pilot). Dash + Drill + Grenade varied from 40.6% against DC01 to 75.0% against K2. Dash + Spike + Grenade led the student scores, but that gap was picked out of sixteen noisy comparisons. Each combo covered 26–32 maps.

| Ordered combo | Student W/L/D | Score | Ordinary W/L/D | Score | Gap | Student vs DC01 | Student vs K2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gust + Mine + Platform | 37/21/6 | 62.5 | 33/27/4 | 54.7 | +7.8 ± 15.1 | 45.3 | 79.7 |
| Dash + Dash + Meteor | 44/20/0 | 68.8 | 49/13/2 | 78.1 | -9.4 ± 14.5 | 71.9 | 65.6 |
| Smoke + Grenade + Laser | 29/29/6 | 50.0 | 28/29/7 | 49.2 | +0.8 ± 12.0 | 31.2 | 68.8 |
| Platform + Dash + Missile | 46/17/1 | 72.7 | 42/19/3 | 68.0 | +4.7 ± 12.4 | 64.1 | 81.2 |
| Missile + Spike + Platform | 36/25/3 | 58.6 | 32/28/4 | 53.1 | +5.5 ± 17.2 | 45.3 | 71.9 |
| Blink + Grenade + Dash | 41/18/5 | 68.0 | 45/14/5 | 74.2 | -6.2 ± 11.0 | 56.2 | 79.7 |
| Dash + Spike + Grenade | 45/13/6 | 75.0 | 33/24/7 | 57.0 | +18.0 ± 14.1 | 70.3 | 79.7 |
| Grenade + Dash + Bow | 36/26/2 | 57.8 | 35/20/9 | 61.7 | -3.9 ± 14.9 | 54.7 | 60.9 |
| Drill + Platform + Gust | 37/26/1 | 58.6 | 38/24/2 | 60.9 | -2.3 ± 12.1 | 56.2 | 60.9 |
| Dash + Drill + Grenade | 35/25/4 | 57.8 | 41/19/4 | 67.2 | -9.4 ± 16.8 | 40.6 | 75.0 |
| Rocket + Smoke + Platform | 34/27/3 | 55.5 | 25/35/4 | 42.2 | +13.3 ± 15.0 | 65.6 | 45.3 |
| Tesla Coil + Push + Shrink Ray | 24/38/2 | 39.1 | 31/32/1 | 49.2 | -10.2 ± 16.2 | 21.9 | 56.2 |
| Growth Ray + Grenade + Mine | 35/18/11 | 63.3 | 35/20/9 | 61.7 | +1.6 ± 13.0 | 54.7 | 71.9 |
| Mine + Magnet Gun + Black Hole | 35/28/1 | 55.5 | 35/27/2 | 56.2 | -0.8 ± 13.1 | 32.8 | 78.1 |
| Laser + Black Hole + Blink | 38/26/0 | 59.4 | 42/20/2 | 67.2 | -7.8 ± 14.8 | 40.6 | 78.1 |
| Spike + Platform + Grenade | 37/21/6 | 62.5 | 41/17/6 | 68.8 | -6.2 ± 17.4 | 48.4 | 76.6 |

When both sides had the same combo, the student scored 43.75% (24/32/8) and ordinary scored 64.06% (38/20/6). That difference of −20.31 ± 14.59 came from 64 games per pilot on just 28 maps. It motivated KM02. The two panels are reported separately.

## Which combos held up across bots?

This exploratory [recount](combo_roles.py) gives a combo credit when the bot carrying it wins, including games where the opponent carried it. Exclude the 128 games with identical loadouts, leaving 1,920 games. Every combo appears in 240 games against the other 15, exactly 60 for each of four bots. Each game contributes to two rows, so the rows are dependent. The four actors also face different opponent pools. The last four columns describe each actor's score while holding that loadout.

Dash + Dash + Meteor had the highest average and was the only combo above 50% for all four bots. Platform + Dash + Missile was close on average but scored 35% with K2. These data suggest reviewing how the student handles the two Dash slots, where ordinary scored 80% against the other combos. Neither the ranking nor its cause is established.

| Combo | W/L/D | Score ± margin | Student | Ordinary | DC01 | K2 |
|---|---:|---:|---:|---:|---:|---:|
| Dash + Dash + Meteor | 156/73/11 | 67.3 ± 5.8 | 68.3 | 80.0 | 62.5 | 58.3 |
| Platform + Dash + Missile | 151/86/3 | 63.5 ± 9.1 | 75.0 | 69.2 | 75.0 | 35.0 |
| Blink + Grenade + Dash | 128/96/16 | 56.7 ± 8.3 | 68.3 | 75.8 | 57.5 | 25.0 |
| Spike + Platform + Grenade | 118/102/20 | 53.3 ± 7.1 | 61.7 | 66.7 | 56.7 | 28.3 |
| Dash + Spike + Grenade | 113/108/19 | 51.0 ± 7.7 | 75.0 | 57.5 | 46.7 | 25.0 |
| Dash + Drill + Grenade | 114/109/17 | 51.0 ± 6.7 | 60.8 | 65.8 | 48.3 | 29.2 |
| Missile + Spike + Platform | 111/110/19 | 50.2 ± 7.1 | 60.0 | 53.3 | 43.3 | 44.2 |
| Laser + Black Hole + Blink | 116/118/6 | 49.6 ± 8.3 | 63.3 | 66.7 | 44.2 | 24.2 |
| Grenade + Dash + Bow | 107/112/21 | 49.0 ± 7.9 | 56.7 | 60.0 | 46.7 | 32.5 |
| Gust + Mine + Platform | 108/115/17 | 48.5 ± 7.9 | 66.7 | 56.7 | 44.2 | 26.7 |
| Drill + Platform + Gust | 111/118/11 | 48.5 ± 7.9 | 60.8 | 61.7 | 47.5 | 24.2 |
| Mine + Magnet Gun + Black Hole | 113/121/6 | 48.3 ± 8.5 | 59.2 | 55.0 | 50.0 | 29.2 |
| Growth Ray + Grenade + Mine | 99/113/28 | 47.1 ± 6.9 | 64.2 | 61.7 | 40.8 | 21.7 |
| Smoke + Grenade + Laser | 99/124/17 | 44.8 ± 6.7 | 50.0 | 48.3 | 52.5 | 28.3 |
| Rocket + Smoke + Platform | 80/149/11 | 35.6 ± 6.7 | 52.5 | 40.0 | 29.2 | 20.8 |
| Tesla Coil + Push + Shrink Ray | 82/152/6 | 35.4 ± 7.0 | 40.0 | 47.5 | 33.3 | 20.8 |

Dash + Dash + Meteor scored above half in 14 matchups and tied Platform + Dash + Missile, with 16 games per matchup. Counting games that reached tick 6,960 as draws left it at 66.25%, while Platform + Dash + Missile fell to 41.67%. The [per-opponent scores](km01_roles.json) follow source order with an empty diagonal. Reproduce with `combo_roles.py C` using the KM01 seal below.

## [KM02](KM02.md) · Independent mirror test

The 20-point deficit did **not** repeat. With 1,024 fresh same-loadout games per pilot on 124 maps the student scored 60.45% (576/362/86) and ordinary scored 59.52% (568/373/83), a difference of +0.93 ± 3.79 points. The interval includes zero and the two rivals gave opposite signs. Against DC01 the gap was −0.68 ± 6.15 and against K2 it was +2.54 ± 5.12. Counting late games as draws gave +0.49 ± 2.98 overall. The focus trio scored 59.38% vs 60.68% (−1.30 ± 10.29). The largest nominal deficit was Drill + Platform + Gust. This is one of sixteen exploratory comparisons.

| Ordered combo | Student W/L/D | Score | Ordinary W/L/D | Score | Gap | Student vs DC01 | Student vs K2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gust + Mine + Platform | 27/33/4 | 45.3 | 34/28/2 | 54.7 | -9.4 ± 14.4 | 48.4 | 42.2 |
| Dash + Dash + Meteor | 42/22/0 | 65.6 | 37/27/0 | 57.8 | +7.8 ± 13.9 | 65.6 | 65.6 |
| Smoke + Grenade + Laser | 46/17/1 | 72.7 | 37/24/3 | 60.2 | +12.5 ± 12.9 | 54.7 | 90.6 |
| Platform + Dash + Missile | 27/19/18 | 56.2 | 28/17/19 | 58.6 | -2.3 ± 13.4 | 43.8 | 68.8 |
| Missile + Spike + Platform | 33/30/1 | 52.3 | 29/35/0 | 45.3 | +7.0 ± 16.4 | 46.9 | 57.8 |
| Blink + Grenade + Dash | 42/16/6 | 70.3 | 40/16/8 | 68.8 | +1.6 ± 17.6 | 67.2 | 73.4 |
| Dash + Spike + Grenade | 32/23/9 | 57.0 | 32/20/12 | 59.4 | -2.3 ± 16.8 | 46.9 | 67.2 |
| Grenade + Dash + Bow | 41/14/9 | 71.1 | 40/15/9 | 69.5 | +1.6 ± 14.4 | 54.7 | 87.5 |
| Drill + Platform + Gust | 32/29/3 | 52.3 | 44/18/2 | 70.3 | -18.0 ± 16.6 | 34.4 | 70.3 |
| Dash + Drill + Grenade | 34/21/9 | 60.2 | 31/26/7 | 53.9 | +6.2 ± 18.1 | 51.6 | 68.8 |
| Rocket + Smoke + Platform | 25/35/4 | 42.2 | 28/30/6 | 48.4 | -6.2 ± 16.8 | 29.7 | 54.7 |
| Tesla Coil + Push + Shrink Ray | 38/24/2 | 60.9 | 42/22/0 | 65.6 | -4.7 ± 13.8 | 59.4 | 62.5 |
| Growth Ray + Grenade + Mine | 45/9/10 | 78.1 | 40/19/5 | 66.4 | +11.7 ± 13.1 | 76.6 | 79.7 |
| Mine + Magnet Gun + Black Hole | 40/24/0 | 62.5 | 31/32/1 | 49.2 | +13.3 ± 14.0 | 50.0 | 75.0 |
| Laser + Black Hole + Blink | 34/29/1 | 53.9 | 42/22/0 | 65.6 | -11.7 ± 15.1 | 40.6 | 67.2 |
| Spike + Platform + Grenade | 38/17/9 | 66.4 | 33/22/9 | 58.6 | +7.8 ± 16.3 | 68.8 | 64.1 |

## Reproduction

Use the CPU environment in KM01.md. The two services each closed with all four worker parity checks. The runner verifies raw game hashes and assignments, and [the separate checker](check_matthew16.py) rebuilds the schedules, native task hashes and scores directly. Use the P and C values below with `matthew16.py verify P C` and `check_matthew16.py C` for KM01, then `mirror16.py verify P C` and `check_matthew16.py C --mirrors` for KM02. The local raw artifacts remain in native/artifacts/rl/km01 and km02.

- [KM01 score](km01_score.json) · release 6c515df8 · P `55f9ec441c4e8ab776e7c5bef66470a37fb286ad55f243ba4a59b29cab8d38bf` · C `e5cfded4c303d58a3eaf8d27780bcf52469e1e5dc680b532186f7617734a3334`
- [KM02 score](km02_score.json) · release 6e3a1402 · P `5e53fcf710e02d873e0b3903d4c8d266236551be1cbd91724310cfe0e0a9359a` · C `036fa8084fa9662caa09a4f33a0eb93a6664007d541dc774d80721268bc77da7`

No general advantage from consolidation on this list. Keep the list as a transfer diagnostic. A subsequent specialist experiment could use double Dash as a target, tracking both Dash slots separately, and hold back new starts for the comparison against broad training. This diagnostic does not change KS05.
