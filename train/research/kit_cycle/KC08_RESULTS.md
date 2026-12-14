# KC08 · transfer from the two-kit teacher

The final student copied its teachers' button probabilities more closely than the weight merge did on all three groups. The largest change was on Bow. It still started abilities more often than its teacher on those histories. Only the [fresh panel](KC09.md) can tell whether the changes helped in play.

[Protocol](KC08.md) · [Closure including every checkpoint and probe statistic](kc08_complete.json) · [Teacher selection](KQ03_RESULTS.md)

## Training

All 18 rounds completed. Joint supplied both film targets, BR01 27579 the unrelated rehearsal. The founder played the opposing seat. The student collected 981,395 decisions across 4,464 games, then made two passes per batch for 288 optimizer updates in total. Turns after the film trigger were rare. Counted below are decisions whose first tick was at least 2,220, regardless of the situation in that game.

| Group | Games | Decisions | From 2,220 | Loss weight |
|---|---:|---:|---:|---:|
| Roll | 1,152 | 258,242 | 11,492 | 25% |
| Bow | 1,152 | 203,874 | 6,960 | 25% |
| Rehearsal | 2,160 | 519,279 | 29,755 | 50% |

The saved merge adds the two quarter-weight contributions separately. The independent check reproduced it bit for bit. Combining them into one half before adding the founder changes 752,235 floats by at most 2.39e−7. Keep the actual saved starting actor in the comparison. Its weights hash to `d1e8ce466643c655cd2555b7d6e747645a71c02ad346d0dc17c21bc94857966b`. Student weights hash to `c1fe445fee56c04a46c8627de3f7ca20e627a480d457a4324574dee635eb32e9`.

## What changed on the same histories

A separate final batch of 248 truncated games supplied 86,053 decisions. Each policy saw the final student's observations with its own recurrent state. Total variation is half the sum of absolute differences across the 16 legal-mask-adjusted button probabilities, averaged over voluntary decisions. It gives longer games more weight. All sampled button codes agree with subsequent input history where available and with per-game applied bit totals. On one terminal row the legal mask differed from the prediction based on the initial kit. The calculation uses the recorded legal mask throughout.

| Group | Decisions | Opening | Locked | Forced change | Voluntary | Blend TV | Student TV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Roll | 20,925 | 64 | 0 | 0 | 20,861 | 2.979% | 2.065% |
| Bow | 21,372 | 64 | 0 | 1,360 | 19,948 | 5.297% | 2.677% |
| Rehearsal | 43,756 | 120 | 0 | 203 | 43,433 | 2.605% | 2.381% |

On Roll's 15,873 voluntary decisions with no previous ability held, teacher, blend and student expected 288, 442 and 309 ability starts respectively. Student actually sampled 305. On Bow's 18,882 such decisions the counts were 387, 408 and 451, with 456 sampled. On Roll the student sampled 279 full ability releases and 88 changes from one nonempty ability combination to another on 4,988 voluntary decisions from a held combination. Corresponding Bow counts were 72 and 986 from 1,066. This excludes mandatory releases and includes combinations. A requested button can fail to activate. These counts say nothing about optimal timing, choice of aim or the effect on wins.

## Closure

Local service bopl-kc08, Dec 13 2026 23:49:03–23:51:33 ET, invocation `afd1694eb29244ed8e8a9283823db467`, release e5f3ec2c, plan file SHA-256 `42e9c8fbccec58e98066d0946f23b372581729dee87bf13303bf85d43fee2ffd`. The CPU verifier and separate reconstruction agree on schedules, all 4,712 game rows, 18 checkpoint receipts, probe totals and distributions. They did not replay optimization or independently regenerate teacher logits. Reproduce the CPU verification in the same environment as [training preflight](KC08.md).

```sh
R=d0af1dc1402097beb8e545810bbf5a483d506027215305552e14aedfbd2ad061
PIN=ccc7b4e72ae34f00d49a0679397cca90f08c742e0c8119eb38717f46a0cc74b0
C=f315515dd4ac22898039460f55f4a0c2eb33333c199df3b22b563b1ad9811407
python -B train/research/kit_cycle/kc08.py verify "$R" "$PIN" "$C"
```
