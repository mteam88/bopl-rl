# Joint ability-button gaps · retrospective · 2026-12-12

In the [zero-delay pilot](../../../docs/ZERO_DELAY.md), **801/4,000** base0 vs 142B games guarantee at least one continuous 30 s stretch with neither side holding any ability button. **701/4,000** guarantee that much even before tick 6,960. Both sides did use ability buttons elsewhere in **763/801** games. The bound was met on 122/124 maps, with 401/2,000 and 400/2,000 games across the two training seeds. This is a timing pattern, not a test of strength, inactivity, intent, available actions, or whether pressing more would help.

All counts except `games` are games meeting each condition. Gap counts are **lower bounds**; brackets are paired bootstrap ranges for the measured ≥30 s bound, not for the true incidence. All evaluation seats used zero artificial delay; base9 refers to *training*. Pinned = Roll/Beam/Platform against Beam/Platform/Roll. Don't sum across rows: scenarios repeat within each track.

| Track and policies | Games | ≥30 s [95%] | ≥60 s | ≥90 s | ≥30 s before cutoff | End ≥6,960 | Never close | Any credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Any3 base0 vs 142B | 4,000 | 801 [18.5–21.6%] | 593 | 346 | 701 | 1,806 | 287 | 1,555 |
| Any3 base0 vs base9 | 4,000 | 813 [18.8–21.9%] | 611 | 361 | 711 | 1,786 | 278 | 1,556 |
| Any3 shared0 vs base0 | 4,000 | 829 [19.2–22.3%] | 627 | 359 | 723 | 1,792 | 246 | 1,592 |
| Pinned base0 vs itself | 2,000 | 121 [4.9–7.4%] | 95 | 35 | 94 | 563 | 376 | 1,757 |
| Pinned shared0 vs itself | 2,000 | 120 [4.8–7.3%] | 95 | 28 | 99 | 588 | 362 | 1,755 |

For base0 vs 142B the 1,806 late games had median length 130.6 s and 290 had a credited kill event, versus 17.5 s and 1,265/2,194 earlier. Longer games afford more chances for gaps; conditioning on duration is **not causal**. The cutoff is the evaluator proxy, not [actual sudden-death entry](../transfer_check/README.md); one shared0 vs base0 game ended in the 6,960–6,962 window, none elsewhere. `credited` counts death events attributed by the evaluator via actor else creator, not necessarily a winning kill, reward or match outcome (299 late events in those 290 games). `engage_s` null means no sampled post-decision state with both active and distance <12, not no combat.

**Replay lead, selected after looking:** pinned ≥30 s gaps occurred on 20 and 23 maps respectively. On map ID 33, *each* pinned matchup had 16/16 games with a guaranteed ≥60 s gap and none sampled close, yet 9/16 and 11/16 games had credit. Same eight pairs reused, not independent replication. Don't infer a kit effect from different models, schedules or gap bounds. A useful future diagnostic is to log actual gap boundaries, legal slots, mobility and range on fresh fixtures, not to reward button presses.

## Bounds and checks

- In `b50a8cfc` see `train/bopl_puffer.h:bopl_latch`, `eval/gpu_eval.c:pool_run_step` and `eval/gpu_eval.py:evaluate_matchup`. `idle_max_s_*` is the longest consecutive run of decisions with **applied** `held & 14 == 0`, independent of jumping, movement, active effects or abilities on cooldown. Rounding seconds to .01 preserves the integer `k = round(15 × seconds)` at 60 ticks/s and four ticks/decision. For `n` decisions the two longest runs are intervals; their intersection is contiguous and at least `kA+kB−n` decisions. Charge the worst partial last decision: `run_ticks = max(0, 4 × (kA+kB−n) − 3)`. Subtract all `max(0,ticks−6960)` tail ticks to bound the part before cutoff. Summing one such run per game guarantees **4,425,821/17,855,402 ticks (24.79%)** in base0 vs 142B.
- A separate bound includes even isolated silent decisions: each seat can use at most `min(n−k, sum(three slot-bit counts))` active decisions. Subtract four ticks per possible active decision across both seats, floor at zero per game. This guarantees **11,797,877/17,855,402 ticks (66.07%)** silent in total. Multi-press and concurrent actions make the bound loose and policy dependent. Not additive to the run bound.
- `report.py` checks local weights against sidecars, parent initialization, receipt settings and participant paths, every ordered `(pair, side)` record against an independent reconstruction of `build_schedule`, clock and telemetry consistency, W/L/D and selected summaries. SHA-256s capture current files, not independent proof of historical binary identity or runtime timing. Any3 swaps kits and seats; pinned kits follow the policy. Bootstrap: 10,000 percentile replicates, resample whole pairs within training seed, shared indices across matched rows, aggregate ticks before division. Descriptive sensitivity to scenario resampling conditional on two checkpoints per continuation, not training variation, family-wise inference, or independent map samples.

From repository root with the original local artifacts:

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=native/artifacts/rl/venv/bin/python; S=train/research/silence
nice -n 15 "$P" -B -m unittest discover -s "$S" -v
nice -n 15 "$P" -B "$S/report.py" | diff -u "$S/report.json" -
```
