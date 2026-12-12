# Does the mature button head give single-slot actions any probability?

Usually very little on the selected histories. The 142B EMA puts less than one part per million on **any one ready ability pressed alone**, summed over ready slots, on 83/114 requests after conditioning on an ability request and the recorded jump bit. On the 66 where the parent gives that conditioning event at least 50% probability, the count is 61/66. This is a property of the policy distribution, not evidence that forcing single presses would win games.

[Report](report.json) · 14 archived rounds, 16,543 active ticks, 4,144 P2 decisions. A **request** is a decision whose recorded button code includes an ability (bits 2, 4 or 8), including repeats, not necessarily a cast or a new press. Of 445 requests, 126/205/92/22 had 0/1/2/3 ready legal singles; **114** had at least two (13 rounds, 91 with jump, 106 recorded chords). One request and two other decisions had no P2 inventory and count as zero ready. The archive had 73 P2 activations in 73 decision windows, 57 of them in the eligible set.

| D0 forward on the same 114 requests | Conditional ready singles: mean | Median | <1e−6 | <1% | Raw ready singles: mean | Raw request, either jump: mean |
|---|---:|---:|---:|---:|---:|---:|
| Parent | 9.670% | 1.33e−10 | 83 | 98 | 2.684% | 70.10% |
| +12.288M, seed 12201 | 10.069% | 3.08e−10 | 79 | 98 | 2.422% | 65.33% |
| +12.288M, seed 12202 | 10.541% | 2.24e−10 | 78 | 95 | 2.450% | 65.85% |

Means hide long tails. Parent conditional probabilities for slots 1/2/3 alone have medians 1.22e−12 / 1.33e−11 / 9.68e−15 on their respective 60/90/100 eligible rows. Chords have 87.94% mean conditional mass, including 78.10% pressing two or more ready abilities. Some chords can still select a later slot: the proxy that takes the first ready pressed bit selects a non-lowest ready slot with mean probability 17.89%, median 3.87e−5. The proxy is not a simulated cast.

## Definitions and limits

- [Actor drift](../actor_drift/README.md) supplies the forced q32 histories (inferred historical D9, **recomputed D0**, repeat four, tap history assumed, FORM off, privileged fields blanked). This probe intercepts its three native button vectors and asserts its entire reference report, including hashes, is unchanged. No new games are sampled. Observations are selected and correlated, not an independent test of play strength.
- At decision start, [V4 slot column 7](../../bopl_rows_v4.h#L633) means `timer > cooldown`, not column 6's `>=`. The probe cross-checks the inventoried body, kit and both flags against raw fixed-point timers. Legal means the button mask allows that single with the recorded jump (bit 1). [Actual entry](../../../native/src/rollout/mod.rs#L12424) also depends on timer changes, input handling, form, ground and ability-specific constraints.
- `raw_` uses a float64 softmax over legal codes. `raw_any_request` and `raw_any_chord` marginalize jump. `raw_event` means request **and** recorded jump; `raw_ready_singles` uses the recorded jump too. `cond_`, `slot_i` and `first_i` normalize directly over `raw_event`'s codes, not over ready codes. `slot_i` requires exactly slot i; `first_i` also counts chords where i is the first ready legal bit pressed. `cond_no_ready` covers codes pressing no ready legal slot. Quantiles are 5/50/95%, one weight per decision; `zero` measures exact floating-point zeros, not native sampler reachability.
- Sensitivities: `eligible_likely` uses the same parent-selected 66 rows for every policy (34/114 had parent `raw_event` below 1%). `eligible_free_body` uses the 57 active, spawned, simulated bodies not already in an ability, suppressed, abilityless or biting at the boundary. `eligible_activated` postselects 57 windows with a P2 activation in the forced trajectory, based on the sum of the three slot telemetry counters. These sets overlap. Parent conditional ready-single medians are 5.42e−14, 3.40e−8 and 9.80e−9, respectively.

## Reproduce

From the repository root, with [actor drift's local inputs](../actor_drift/report.json) and CPU 7 available. Do not run with a PAUSE marker set.

```bash
set -o pipefail
d=train/research/button_support
P=native/artifacts/rl/venv/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
nice -n19 taskset -c 7 "$P" -B -m unittest train.research.button_support.test_support
nice -n19 taskset -c 7 "$P" -B "$d/support.py" | cmp - "$d/report.json"
```
