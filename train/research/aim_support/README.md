# Does a changing stick byte imply a four-tick aiming bottleneck?

**Not by itself.** A single direction can reproduce the exported projectile kinematics in all 15 changing-stick shot windows tested. There is a clearer short-horizon *movement* limitation: 47 of 53 larger unavoidable position errors occurred on transitions into or out of neutral. The historical bot never sent a neutral byte, yet on **703 of 4,131** windows replacing its input with neutral reproduced every exported state. Do not reward matching a human's marginal stick histogram.

[Probe](probe.py) · [Aggregate results](report.json) · 2026-12-12 · CPU only

## What was tested

One December 11 development session, 14 local games, P1 human, P2 historical bot at [inferred observation delay 9](../mac_runtime/README.md). Both were configured as gamepad, where the [stick is also movement](../../../native/src/rollout/mod.rs): [0 is neutral, 1–255 are wrapped unit directions](../../../native/src/world.rs). This is not keyboard play. No network queried, no delay inserted, no training or scoring. These games cannot validate a delay-zero policy.

The unmodified replay advances one tick at a time after 240 verified neutral warmup ticks. Its Linux q32 state stream (reset through natural terminal) matched the [previous headless differential's](../mac_identity/README.md) SHA-256 in all 14 games, covering 16,557 states. Different q32 binary, same streams; no claim of Unity identity or .NET validation of altered paths. The research export has form bodies off and pickups off. Rust placeholder build labels are not admission evidence.

At each four-tick boundary fork the actual pre-input simulator state, including RNG. For the angle intervention preserve **every** button on every tick, including within-window human button changes, and all of the other player's inputs. P2's recorded input was constant over every window. Run each branch from the same snapshot, discard after four ticks, never feed back into the replay. Verify replaying the true angles reproduces all four state wires on every searched window. This isolates the local stick effect; it is *not* playing against a replay. P1's buttons may themselves require faster control and this probe deliberately does not test that.

There were 16,543 episode ticks in 4,144 windows. The best constant-byte Hamming error was 4,066 ticks (sum of window length minus modal byte count). Exclude the 13 short tails (19 ticks) from forks. Of 4,131 full windows, 2,127 changed P1 stick; the other 2,004 can be represented exactly. The main comparison below only uses the changed windows.

| Replacement for P1 | Any wire differs | Last wire differs | P1 position differs | Distance >0.01 | Distance >0.1 |
|---|---:|---:|---:|---:|---:|
| `r4`: repeat byte at tick 0 | 1,330 | 1,326 | 655 | 304 | 141 |
| `r2`: repeat bytes at ticks 0 and 2 twice each | 1,069 | 1,001 | 410 | 151 | 69 |
| `oracle`: best constant byte, including 0 | 1,202 | 1,000 | 599 | 116 | 53 |

`r2` and `r4` are subsampling baselines, **not trained policies**. Each oracle column is an independent hindsight minimum; one input need not attain all minima. Enumerate every candidate unless one reproduces all four wires, in which case every loss is zero. 313,571 constant trials. `*_end` denotes a last-wire difference, not an episode end. Early termination before tick four counts as a miss and infinite distance. No early ends for the displayed methods/minima. `*_xy` uses the exported P1 player position, not every body or velocity, in Q32.32 world units. Thresholds illustrate scale, not gameplay relevance. Wire equality covers the [ABI](../../../sim/abi/bopl_rl.h), not all latent state or future play.

## Where the errors are

- **Direction only:** 1,820 changing windows without neutral. Grouped by maximal pairwise circular distance, the 1–4, 5–16 and 17–127 bin groups had 2/1,022, 1/596 and 3/202 unavoidable position misses above 0.1 respectively. Even the smallest group by angle had 359 end-wire misses; small motion does not imply state equality.
- **Neutral transitions:** on 307 windows containing both 0 and nonzero bytes, constant-byte minima missed the last wire on 256 and position by >0.1 on 47. A second hindsight search (`mask_oracle`, 16,562 trials) preserves recorded neutral timing and chooses one nonzero direction for every nonneutral tick. That yields 63 and 3 misses respectively. This uses future information; the two sets of candidates are not nested. Across all changed windows, 52/53 larger constant-byte misses had unchanged buttons and 53/53 had no ability button down. A form could still be active.
- **Shots:** 22 full windows with a P1 `arrows_fired` increment, 20 with an exported active P1 Bow projectile at the end. All 15 changing-stick shot windows had one or more visible. On these 15, `r4` altered the sorted exported set `(id,x,y,vx,vy)` on 4, `r2` on 3, `oracle` on 0. The set includes prior projectiles, not necessarily the new one. Neither subsampling baseline changed either seat's final cumulative activation, arrow, hit or death counters on any of the 2,127 windows. That is not evidence of equal eventual hit rates.
- **Neutral equivalence:** human 933/4,144 neutral grid starts (3,688/16,543 ticks), bot zero. Independently replace each seat's stick with zero throughout each full window. Exact four-wire matches: bot 703/4,131, human 1,203/4,131 (includes 774 actual all-zero); restricting to no ability button on that seat: 559/3,691 and 798/2,789. This does not distinguish intentional stopping from ignored inputs. Conversely, testing **all** 255 nonzero constants on the 774 all-zero human windows (197,370 trials) found 655 with an exact path match, most often 17 matching directions. On 119 none matched, but only 4 lacked a direction within 0.01 position and none lacked one within 0.1. These are existence tests, not estimates of how easily a learner finds these actions.

## Decision

The counts are a census on one correlated development trace, not independent trials. They identify short-horizon representability only. Do not infer strength, add a behavior reward, or double inference on this evidence. If there is a measured movement deficit in fresh delay-zero play, isolate control bandwidth from observation rate first: compare one direction per four ticks with and without a learned within-window neutral mask, preserving the all-on and all-off cases. Keep the same decision clock, ability controls, opponent distribution and training budget. Account for the direction only when used in the joint action log probability. Compare at matched simulator ticks and report throughput; predeclare paired outcomes against unseen responsive opponents, balanced seats, independent training seeds and stall checks. Reject an improvement confined to input statistics. Test fully reactive faster inference separately if warranted. No change to live settings or experiments here.

## Reproduce

Requires the local [Mac archive and Linux libraries](../mac_runtime/README.md), exact q32 pin in the script, original differential receipt and a clean `BOPL_*` environment. From repository root (substitute one available CPU as needed):

```bash
set -o pipefail
d=train/research/aim_support
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n15 taskset -c 9 native/artifacts/rl/venv/bin/python -B "$d/probe.py" | diff -u "$d/report.json" -
```

Two runs reproduced the same JSON. No replay files or per-game trajectories are included.
