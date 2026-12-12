# S01 · Removing ability buttons cripples the frozen policy

**Material deficit under the [locked rule](PROTOCOL.md).** This rules out a narrow explanation of [long gaps](../silence/README.md): that the mature 142B policy hardly needs ability buttons against itself. It does not establish good selection, aiming, timing, or adaptation to human play.

| Intervention on one side | Unique games | W/L/D by role | Score | Difference vs raw (95% map bootstrap) | ≥6960 ticks | Timeouts |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 248 | 237/237/22 | 50% by construction | — | 117 | 3 |
| Off throughout | 496 | 35/458/3 | 7.36% | −42.64 pp [−44.86, −40.22] | 258 | 0 |
| Wait until tick 6960 | 496 | 133/343/20 | 28.83% | −21.17 pp [−24.90, −17.14] | 258 | 6 |

Raw is the same 248 games viewed from both seats, **not 496 independent games**. Interventions each replay one treated seat at a time against the unmodified responding policy at zero delay. Off scored 10.89% in any-3 and 3.83% in mirrors. Across the 124 map averages, 119 were negative, five unchanged and none positive. Off stripped 137,374 decision requests, changed 491/496 action/telemetry histories and produced zero treated slot activations.

Restoring normal choices late recovered **21.47 pp [17.74, 25.40]** vs Off. Both interventions scored 30.24% when games reaching the cutoff count as draws: the 238 earlier endings match, while 251 of the 258 later histories diverged and 124 winners changed. This is a fixed cutoff, not detected sudden death or a forced cast. Existing latches may persist. Off removes movement options too, and leaves aim conditioned on the original buttons. It measures disruption of this policy, not the potential of an agent trained to evade. All intervals condition on the weights and sampled fixtures, not other seeds of training.

**Checks.** No dropped fixtures or world failures. Nonfatal observation truncation counts: 5,692 in 3 raw games, 1,356 in 3 Off, 4,222 in 5 Wait. All retained. Exploratory deletion of **every** affected map (39, 49, 50, 105, 112) leaves Off 7.67% and Wait 28.15% (476 each). A separate audit reproduced all three contrasts and checked schedule, hashes and prefixes without using the scorer. Prefixes hash applied actions and telemetry, not full world states. The archive has winner indices and terminal flags but not raw player flags or the temporary binding's binary hash.

2026-12-12 · protocol `c0bcdaff`, runner `562a2527`, scorer `0f630e7f`. Reproduce [metrics](metrics.json) with the original inputs installed from repo root (builds a private binding). Uncompressed SHA-256 `36769f71f4de9f08f95fc7e89842a49d9aacdffc8bf724c4b5293c027f5c9677`.

```bash
set -o pipefail
d=train/research/suppression
"$d/score.sh" native/artifacts/rl/suppression01/games.jsonl.gz | cmp "$d/metrics.json" -
```
