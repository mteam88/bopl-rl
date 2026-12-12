# Hidden-rival sensitivity in responsive D0 self-play

CPU only, 2026-12-12. The scripted hidden-state witnesses in
[scene_effect](../scene_effect/README.md) establish *possible* influence, not
frequency. Here both players use the frozen 142B EMA, sampling the stock native
actor at temperature 1. Only stock inputs, actions and recurrence advance the
trajectory. Counterfactuals are one-decision probes, not paired game outcomes.

## Exposure and sensitivity

| Opening sample | Games with 19 | Games exposed | Hidden spells | Hidden seat decisions | Game bootstrap 95% range |
|---|---:|---:|---:|---:|---:|
| Random concrete triples | 10/64 | 9/64 | 14 | 427/27,974 (1.53%) | 0.62–2.55% |
| One 19 vs authored kit | 32/32 | 27/32 | 52 | 1,449/14,212 (10.20%) | 8.39–11.94% |

Mean joint action total variation (TV), comparing **stock vs one change**
with the same pre-decision recurrent state. All-seat means include zeros when
visible; hidden means include zeros when the edit makes no change.

| Hidden-time edit | Random hidden | Random all | Enriched hidden | Enriched all |
|---|---:|---:|---:|---:|
| Remove rival scene | .7655 | .01168 | .7521 | .07668 |
| Freeze six slot fields | .1573 | .00240 | .1786 | .01821 |
| Freeze active/charge only | 0 | 0 | .0012 | .00012 |
| Advance inferred clocks | .0471 | .00072 | .0255 | .00260 |

- **Removal is not a measure of the benefit of hidden information.** As in
  [public_scene](../public_scene/README.md), this removes rival slots (including
  kit identity), substitutes a hidden player, and filters candidate colliders
  before reductions. The effect is large but conflates erasing potentially
  known facts with withholding new data and may be out of distribution.
- **Freeze** keeps the rest of the stock row, replacing only rival slot columns
  4,6,7,8,9,13 (progress, both readiness flags, active, charge, remaining) with
  the corresponding last-visible values. 1,281/1,281 and 4,347/4,347 slots
  matched by index and ability ID, excluding ambiguous last-visible keys. That
  is not proof of the same underlying slime after a clone or transformation.
  362/427 and 1,304/1,449 hidden seat rows changed. Most sensitivity is in aim:
  median Euclidean changes in the mean aim stick were just .0094 and .0097
  (scale 0–2), despite occasional near-total redistribution of probability.
- **Active and charge** alone changed only 0/427 and 7/1,449 inputs. No general
  absence of sensitivity follows: there was nothing to perturb in most cases.
  Neither sample covers a strong human's distribution of casts.
- **Clock forecast** (exploratory, added after the first run): use only
  last-visible slot dynamics and elapsed game time (global column 0 × 120),
  assume no new casts and unpaused timers; recompute readiness, progress and
  remaining, keep prior active/charge and cooldown. Column 5 is *not* reliably
  static: it changed on 0 and 27 hidden slots. Invisibility sets its cooldown
  to 10,000 seconds until restored (`native/src/rollout/mod.rs`), but column 5
  saturates at 60. Treating it naively as 60 caused a >1e−4 scalar discrepancy
  in every hidden row. Restoring this known sentinel from the last visible
  saturated 19 slot reduced those counts to 68/427 and 201/1,449. Median hidden
  joint TV was 1.6e−6 and 1.7e−6, yet maxima reached 1.000 and .871. This
  forecast is conditional on the writer's visible data, **not** human-visible
  evidence, and leaves all other stock signals intact. The tail can include
  clock pauses and forecast errors as well as genuinely new information.

The large scene-removal response therefore should not drive training decisions
by itself. First establish actual per-observer HUD and render cues; retain
justified known kit and clock history, gate newly hidden updates before all
reductions, and retrain under matched rules. These probes establish neither a
win-rate effect nor fairness, and miss cumulative recurrent effects. They are
not a test of the live client, packed GPU writer, or a new policy.

## Reproduce and audit

```sh
R=train/research/scene_play
bash "$R/run.sh" --smoke  # scripted latch test and three openings
bash "$R/run.sh" | cmp "$R/report.json" -
```

Use the existing host artifacts and venv; hashes and versions in `report.json`.
CPU 9, nice 15, single-threaded math. q32 Rust simulator, FORM_BODY=0, no ability
spawns, D0, four ticks/decision, 10,800-tick game horizon, v4 ablation 112,
legacy action flags 0. All 42,186 stock actor rows (privileged critic block
zeroed), geometry, and masks matched a fresh re-encode byte-for-byte. The
tracker uses each seat's applied aim before ray construction, reconstructs
its actual three-decision history, button runs, latch and mask, then finishes
geometry. The candidate filter preserved masks, visible rows, hidden observers'
own slots and borrowed simulator state. All 1,876 hidden observations followed
nonneutral inputs. 105 masks restricted actions; no sampled long holds. A
separate scripted 40-seat-decision Bow control exercised six latched masks and
two additional restricted masks and is excluded from the samples.

PCG64(81792100) draws maps from 0–123 with replacement. Independent random
triples use IDs 2–38 except 12,15 with replacement. Enriched games alternate
the 19 seat, insert it at a random slot among two other random non-19 picks,
and face one of 21 authored `lineups-human-mix.txt` kits uniformly. Both seats
are bots. The first 256 decisions per seat or earlier terminal are included;
45/64 and 23/32 games hit the cap. These are **opening** frequencies, not a
full match, training-mixture, or human estimate. Do not pool strata.

Each `games` entry is `[seed,map,kit0,kit1,seat decisions,hidden,spells,scene TV
sum,freeze TV sum,active TV sum,clock TV sum]`. The CPU sampler uses a fresh
Torch generator per game (seed + 1,000,000). Joint TV uses all 20,480 outcomes,
including conditional aim and legal masks; see `scene_effect/probe.py`.
`all_bootstrap95` gives descriptive percentile intervals for ratios of sums
resampling games 10,000 times (seed 81792197), stratified by caster seat in the
enriched arm. With nine exposed random games, tail uncertainty is substantial;
a zero bootstrap interval from no observed changes is **not** an exclusion bound.
