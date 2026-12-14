# Second specialist cycle · December 13

**The student kept the targeted gains, but ordinary continuation matched it.** Both finished with 664 wins in 992 games. KC03 drew two extra games, worth one point. With late games marked as draws the order flips, 68.35% vs 68.70%. There is no basis here for scaling this restart recipe.

[Training](TRAIN.md) · [Merge](MERGE.md) · [Screen](SCREEN.md) · [All counts and deltas](score.json) · [Independent check](check.py)

| Test | Original | KC01 | Ordinary | KS02 midpoint | KC03 | KC03 − ordinary, pp |
|---|---:|---:|---:|---:|---:|---:|
| Film vs original | 49.80% | 57.06% | 62.10% | 61.09% | 61.29% | −0.81 ± 7.34 |
| Brawl vs original | 63.91% | 76.41% | 72.98% | 73.79% | 73.99% | +1.01 ± 6.31 |
| Reordered vs R2 | 71.77% | 72.18% | 79.23% | 72.98% | 74.80% | −4.44 ± 6.62 |
| Other vs K2 | 57.26% | 58.06% | 55.85% | 58.06% | 60.48% | +4.64 ± 6.28 |
| Equal weight | 60.69% | 65.93% | 67.54% | 66.48% | 67.64% | +0.10 ± 3.36 |

Each cell above the last row has 248 games. Draws earn half. Paired 1.96 SE half-widths use 124 map clusters. KC03 scored 664/314/14 W/L/D, +6.96 ± 3.75 pp vs original, +1.71 ± 3.48 vs KC01 and +1.16 ± 3.64 vs midpoint. The old mean scored 66.53%. The two KS02 teachers, tested only on their specialties, scored 62.10% on film and 73.39% on Brawl. Their differences from ordinary were 0 and +0.40 pp. No convincing teacher advantage to transfer. Different opponents across tracks prevent attributing the reordered result to order alone. One training draw, fixed opponents, no human inference.

The [training record](training.json) covers 439,060 on-policy decision starts across 12 rounds. Both 600-update specialists started from KC01. They completed 23,902 and 55,778 matches respectively, vs 28,325 for the 1,200-update control. Each path used 29,491,200 RL decisions. Distillation was extra. Matching decisions leaves different opening exposure. The [history check](revisit.json) used 4,144 historical decisions after training. On 262 dual-ready decisions the film teacher reached 1% probability of requesting Platform without Beam once, the student never. This is a poor proxy for good play given the [reactive branches](../film_reactive/README.md). No recorded packet was a training target.

## Local receipts

All seals are SHA-256. Training and merge passed CPU verification. Both scorers agreed on all 6,448 panel rows, 26 hashes and paired differences. They check files and arithmetic without resimulating games.

- KS02 invocation `229e84ee82ef45c7a285de32dd67dd9f`, seal `c4f34418bd8c95ede4e2bcc1f5c671f27abcc13524b00dda37e3038d345efa7f`.
- KC03 invocation `890ef2317f9a4463a6f2445b3e968e85`, seal `ea448870ae20483ede9d4117b81670a03a857e2d5a1f438f40de16534a73022d`, round12.bin `192837f59a47a76ceca54a09d534e56d943fec42669dfd5729c34d0594b0f62c`.
- KC04 invocation `aa33c17e14a84c25a3c55591de714c54`, pin `a49be5a2e17d563937cc15182d41e3101141aacffaa5b4784b66aab21894c6a3`, receipt `4f434617ebb6bfb191e19697f6fa6389231148aa0d4d46f09494698a6dbf13fb`, score `6c9c8597b524d519bb91fd2edcaf916e6a1ba07343e541a85f72f374098693ee`.

## KB03 · the escape buys time and costs opportunities

[Film](../film_reactive/README.md) · [Frozen rule](THREAT.md) · [Dispatch](release.py) · [Receipt](release.json) · [CPU rerun](replay_release.py) · [Rerun counts](release_replay.json)

At tick 2,220 of one recorded prefix, releasing the buttons once avoided a hit on all 48 trials. The same input failed in 32/32 trials with an earlier opponent takeover. On 992 fresh paired starts the observable rule triggered on 47 across 39 maps. Seven results improved, nine worsened, 31 stayed equal. Among these 47, losses within 180 ticks fell from nine to six but games still running at that time rose from ten to 29. Early wins and draws together fell from 28 to 12. Final points fell from 29 to 28. Across all starts, 49.34% → 49.24%, −0.10 ± 0.81 pp. No general release override. Look for opportunities where keeping Beam cannot already win.

KB02 invocation `f9584e82f99745eda495bd7e3e317168` failed at the in-lock spec check before any games. The mock context consumed the spec keyword. Left that reservation empty and unchanged, added an explicit binding check, and froze new streams for KB03 at ef71e717. Invocation `ea2ae0b02424481abd1e53101129e0a0`. Receipt `16350a2161d8090c517707b11249408c1457e509e5c9c2e2a2e72b2aeb599e5d`. Replayed all 1,984 games on CPU from both sampled packet streams, independently recomputing the first qualifying observation, applying the release in the edited arm and checking terminal ticks and outcomes. This validates the replay within the same simulator and does not rerun inference.

[Independent training-table reconstruction](order_counts.py) matches all [KS02 exposure counts](ks02_exposure.json) from the per-worker xorshift streams. Film completed 11,999 Roll and 11,903 Bow matches. Its 14,745,600 decisions include between 7,192,704 and 8,652,928 on Roll. We count an entire 128-step worker interval toward the lower bound only if every possible deal in that interval used Roll. The upper bound includes the whole interval if any did, including resets exactly at the end. The interval reflects incomplete timing in the trace.
